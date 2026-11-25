/*
 * Copyright (c) 2025-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */
#include "config.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "nccl_ofi.h"
#include "nccl_ofi_log.h"
#include "nccl_ofi_param.h"
#include "nccl_ofi_platform.h"

#include "cm/internal.h"

namespace nccl_ofi_cm {

/* ---- Handles. Each holds a pointer to an object that manager_state owns. ---- */

template <typename T>
void handle<T>::reset() noexcept
{
	if (p == nullptr) {
		return;
	}
	p->state.release(*p);
	p = nullptr;
}

template class handle<handshake>;
template class handle<listen_state>;

int connection::test_ready() noexcept
{
	assert(p);
	return p->state.test_ready(*p);
}

std::span<const std::byte> connection::peer_data() const noexcept
{
	assert(p);
	return p->peer_data;
}

void connection::set_response_data(std::span<const std::byte> data) noexcept
{
	assert(p);
	p->state.set_response_data(*p, data);
}

nccl_net_ofi_conn_handle listener::get_handle() const noexcept
{
	assert(p);
	return p->state.get_handle(*p);
}

int listener::accept(connection &out) noexcept
{
	assert(p);
	try {
		return p->state.accept(*p, out);
	} catch (const std::bad_alloc &) {
		return -ENOMEM;
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("CM accept failed: %s", e.what());
		return -EINVAL;
	}
}

/* ---- Manager. Owns manager_state. connect() does not throw. ---- */

manager::manager(nccl_net_ofi_domain_t &domain, nccl_net_ofi_ep_t &ep, size_t data_size)
	: state(std::make_unique<manager_state>(domain, ep, data_size))
{
}

manager::~manager() = default;

listener manager::listen()
{
	return state->listen();
}

int manager::connect(const nccl_net_ofi_conn_handle &peer, std::span<const std::byte> data,
		     connection &out) noexcept
{
	try {
		return state->connect(peer, data, out);
	} catch (const std::bad_alloc &) {
		return -ENOMEM;
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("CM connect failed: %s", e.what());
		return -EINVAL;
	}
}

/* ---- manager_state: constructor and destructor ---- */

manager_state::manager_state(nccl_net_ofi_domain_t &domain, nccl_net_ofi_ep_t &transport_ep,
			     size_t data_size_arg)
	: ep(domain, transport_ep),
	  data_size(data_size_arg),
	  buff_mgr(ep, msg_size()),
	  next_id(0)
{
	ep_addr.addr_len = MAX_EP_ADDR;
	if (ep.get_ep_address(ep_addr.addr, ep_addr.addr_len) != 0) {
		throw std::runtime_error("Failed to get CM endpoint address");
	}

	const size_t num_rx_buffers = ofi_nccl_cm_num_rx_buffers();
	if (num_rx_buffers < 1) {
		NCCL_OFI_WARN("Invalid value for OFI_NCCL_CM_NUM_RX_BUFFERS: %zu", num_rx_buffers);
		throw std::runtime_error("Invalid value for OFI_NCCL_CM_NUM_RX_BUFFERS");
	}

	std::lock_guard guard(lock);
	for (size_t i = 0; i < num_rx_buffers; ++i) {
		post_recv(recv_buffers.emplace_back(*this, buff_mgr.allocate_conn_msg()));
	}
}

manager_state::~manager_state()
{
	/* Libfabric imposes two key cleanup constraints:
	 *
	 * 1. Memory registrations (MRs) associated with an endpoint must be closed
	 *    before the endpoint itself.
	 *
	 * 2. Memory buffers used with Libfabric transmission interfaces must not be
	 *    released, deregistered, or reused until either a completion event is
	 *    received or fi_close() on the endpoint returns. For receive buffers,
	 *    this typically requires cancellation support, which not all providers
	 *    implement.
	 *
	 * For non-FI_MR_ENDPOINT providers:
	 *   We close the endpoint here before buffer cleanup. The first constraint
	 *   does not apply (MRs are not bound to the endpoint), and closing the
	 *   endpoint satisfies the second constraint.
	 *
	 * For FI_MR_ENDPOINT providers:
	 *   We skip closing the endpoint here, as there are MRs still associated
	 *   with this endpoint. The remaining cleanup code is not entirely correct,
	 *   as the MR cleanup that happens as part of buffer class destruction only
	 *   obeys the first rule, and not the second. To properly support
	 *   FI_MR_ENDPOINT, the buffers also need to be cancelled, but this code
	 *   appears to work with CXI, so is a reasonable first step.
	 */
	if (!endpoint_mr) {
		ep.close_ofi_ep();
	}
}

/* ---- Operations the transport starts. Each takes lock, except get_handle(). ---- */

listener manager_state::listen()
{
	std::lock_guard guard(lock);
	uint64_t id = next_id++;
	auto [it, inserted] = listeners.try_emplace(id, *this, id);
	assert(inserted);
	return listener(&it->second);
}

nccl_net_ofi_conn_handle manager_state::get_handle(const listen_state &ls)
{
	nccl_net_ofi_conn_handle handle = {};
	memcpy(handle.ep_name, ep_addr.addr, ep_addr.addr_len);
	handle.comm_id = ls.id;
	return handle;
}

int manager_state::connect(const nccl_net_ofi_conn_handle &peer,
			   std::span<const std::byte> data, connection &out)
{
	assert(data.size() == data_size);

	std::lock_guard guard(lock);
	handshake &hs = new_handshake(false, ep.av_insert_address(peer.ep_name));

	nccl_ofi_cm_conn_msg &msg = hs.msg_body();
	msg.type = nccl_ofi_cm_conn_msg::SEND_CONN_MSG;
	msg.local_id = hs.id;
	msg.remote_id = peer.comm_id;
	msg.conn_ep_name = ep_addr;
	std::ranges::copy(data, static_cast<std::byte *>(msg.get_transport_data()));

	out = connection(&hs);
	return 0;
}

int manager_state::accept(listen_state &ls, connection &out)
{
	std::lock_guard guard(lock);
	retry_recvs();

	if (ls.queue.empty()) {
		return 0;
	}

	/* The CONNECT stays queued until its handshake exists, so an allocation
	   failure loses nothing. */
	pending_connect &conn = ls.queue.front();
	handshake &hs = new_handshake(true, conn.peer_addr);
	hs.peer_data = std::move(conn.peer_data);

	nccl_ofi_cm_conn_msg &msg = hs.msg_body();
	msg.type = nccl_ofi_cm_conn_msg::SEND_CONN_RESP_MSG;
	msg.local_id = hs.id;
	msg.remote_id = conn.peer_id;
	msg.conn_ep_name = ep_addr;
	ls.queue.pop_front();

	out = connection(&hs);
	return 0;
}

void manager_state::set_response_data(handshake &hs, std::span<const std::byte> data)
{
	assert(hs.acceptor);
	assert(data.size() == data_size);

	std::lock_guard guard(lock);
	std::ranges::copy(data, static_cast<std::byte *>(hs.msg_body().get_transport_data()));
}

int manager_state::test_ready(handshake &hs)
{
	std::lock_guard guard(lock);
	retry_recvs();

	if (hs.error != 0) {
		return hs.error;
	}

	if (hs.send == send_state::unsent) {
		auto mr_handle = static_cast<endpoint::mr_handle_t *>(hs.msg->mr_handle);
		int ret = ep.send(hs.msg_body(), msg_size(), *mr_handle, hs.peer_addr, hs);
		if (ret == -FI_EAGAIN) {
			/* There is no retry queue. Shared-comm mode requires that the
			   RESPONSE is posted only from the transport's accept() path.
			   test_ready() is that path. NCCL calls connect() or accept() again
			   until it gets a comm, so the next test_ready() tries again. */
			return CM_CONN_INCOMPLETE;
		} else if (ret != 0) {
			return ret;
		}
		hs.send = send_state::posted;
	}

	bool ready;
	if (hs.acceptor) {
		/* The ready rule of the accept side depends on data_progress_auto.

		   NCCL in shared-comm mode starts several connections in parallel. It uses
		   the first comms that connect. For this to work, accept() must return a
		   comm as soon as the plugin has posted the RESPONSE. It must not wait for
		   the completion of the RESPONSE.

		   With auto progress, the provider completes the posted RESPONSE without a
		   CQ poll from the plugin. So the CM reports ready when the RESPONSE is
		   posted. The CM keeps the handshake until the completion arrives
		   (release_if_unused).

		   Without auto progress, the CM reports ready only when the RESPONSE
		   completes, so accept() returns NULL until then. In shared-comm mode this
		   pairs the wrong comms. Then NCCL deadlocks. So shared-comm mode needs auto
		   progress. */
		ready = data_progress_auto || hs.send == send_state::complete;
	} else {
		ready = hs.send == send_state::complete && hs.response_received;
	}
	return ready ? CM_CONN_COMPLETE : CM_CONN_INCOMPLETE;
}

void manager_state::release(handshake &hs)
{
	std::lock_guard guard(lock);
	hs.held = false;
	release_if_unused(hs);
}

void manager_state::release(listen_state &ls)
{
	/* Queued CONNECT messages hold no buffers. dispatch() drops a later
	   CONNECT, because it finds no listener. */
	std::lock_guard guard(lock);
	listeners.erase(ls.id);
}

/* ---- Handshake lifetime. Callers hold lock. ---- */

handshake &manager_state::new_handshake(bool acceptor, fi_addr_t peer_addr)
{
	uint64_t id = next_id++;
	auto [it, inserted] = handshakes.try_emplace(id, *this, id, acceptor, peer_addr,
						     buff_mgr.allocate_conn_msg());
	assert(inserted);
	return it->second;
}

void manager_state::release_if_unused(handshake &hs)
{
	/* While the send is posted, Libfabric can still read hs.msg */
	if (!hs.held && hs.send != send_state::posted) {
		handshakes.erase(hs.id);
	}
}

/* ---- CQ handlers. Run under ep_lock, then take lock. ---- */

int handshake::handle_cq_entry(nccl_net_ofi_ep_t &, struct fi_cq_entry *, uint16_t)
{
	/* on_send_done() can free this object. Do not touch it after. */
	state.on_send_done(*this, 0);
	return 0;
}

int handshake::handle_error_entry(nccl_net_ofi_ep_t &, struct fid_cq *cq,
				  struct fi_cq_err_entry *err_entry, uint16_t)
{
	PlatformManager::get_global().get_platform().log_cq_error(this, cq, err_entry, "cm");
	/* err_entry->err is a Libfabric error code. Codes below FI_ERRNO_OFFSET are errno
	   values. Codes above it are Libfabric-specific. nccl_net_ofi_retval_translate()
	   handles both, so pass -err up as is. Special handling of prov_errno belongs
	   here. test_ready() returns the error while a handle holds the handshake.
	   on_send_done() can free this object. Do not touch it after. */
	state.on_send_done(*this, -static_cast<int>(err_entry->err));
	return 0;
}

void manager_state::on_send_done(handshake &hs, int err)
{
	std::lock_guard guard(lock);
	hs.send = send_state::complete;
	if (err != 0) {
		hs.error = err;
	}
	release_if_unused(hs);
}

int recv_buffer::handle_cq_entry(nccl_net_ofi_ep_t &, struct fi_cq_entry *, uint16_t)
{
	state.on_recv(*this);
	return 0;
}

int recv_buffer::handle_error_entry(nccl_net_ofi_ep_t &, struct fid_cq *cq,
				    struct fi_cq_err_entry *err_entry, uint16_t)
{
	/* Do not log FI_ECANCELED. The EFA provider before Libfabric 1.22 reports a
	   cancel for each posted receive when the endpoint closes. These are harmless.
	   Libfabric 1.22 and later do not report them. The plugin never calls
	   fi_cancel(), so no other cancel can come. */
	if (err_entry->err != FI_ECANCELED) {
		PlatformManager::get_global().get_platform().log_cq_error(this, cq, err_entry,
									  "cm");
	}
	state.on_recv_error(*this);
	return 0;
}

void manager_state::on_recv(recv_buffer &buf)
{
	std::lock_guard guard(lock);
	buf.posted = false;
	try {
		dispatch(*static_cast<const nccl_ofi_cm_conn_msg *>(buf.msg->ptr));
	} catch (const std::exception &e) {
		NCCL_OFI_WARN("CM: dropped a message: %s", e.what());
	}
	post_recv(buf);
}

void manager_state::on_recv_error(recv_buffer &buf)
{
	std::lock_guard guard(lock);
	buf.posted = false;
	post_recv(buf);
}

/* ---- Receive buffers and dispatch. Callers hold lock. ---- */

void manager_state::dispatch(const nccl_ofi_cm_conn_msg &msg)
{
	auto data = std::span(static_cast<const std::byte *>(msg.get_transport_data()), data_size);

	if (msg.type == nccl_ofi_cm_conn_msg::SEND_CONN_MSG) {
		auto it = listeners.find(msg.remote_id);
		if (it == listeners.end()) {
			NCCL_OFI_WARN("CM: dropped a connect message for unknown listener %lu",
				      msg.remote_id);
			return;
		}
		it->second.queue.push_back({
			.peer_addr = ep.av_insert_address(msg.conn_ep_name.addr),
			.peer_id = msg.local_id,
			.peer_data = {data.begin(), data.end()},
		});
		return;
	}

	/* Accept a RESPONSE only for a connect side that still waits for one. The CM
	   never reuses an id, so a late RESPONSE cannot reach another connection. */
	auto it = handshakes.find(msg.remote_id);
	if (it == handshakes.end() || it->second.acceptor ||
	    it->second.send == send_state::unsent || it->second.response_received) {
		NCCL_OFI_WARN("CM: dropped a connect response for unknown id %lu",
			      msg.remote_id);
		return;
	}
	it->second.peer_data.assign(data.begin(), data.end());
	it->second.response_received = true;
}

void manager_state::post_recv(recv_buffer &buf)
{
	auto conn_msg = static_cast<nccl_ofi_cm_conn_msg *>(buf.msg->ptr);
	auto mr_handle = static_cast<endpoint::mr_handle_t *>(buf.msg->mr_handle);
	memset(conn_msg, 0, msg_size());

	/* endpoint::recv() logs errors other than -FI_EAGAIN. The next accept()
	   or test_ready() tries again. */
	buf.posted = ep.recv(*conn_msg, msg_size(), *mr_handle, buf) == 0;
}

void manager_state::retry_recvs()
{
	for (recv_buffer &buf : recv_buffers) {
		if (!buf.posted) {
			post_recv(buf);
		}
	}
}

/* ---- Drain. The endpoint destructor calls manager::drain() before ~manager. ---- */

bool manager_state::response_in_flight()
{
	/* The drain exists for the RESPONSE. A comm on the accept side can exist while
	   its RESPONSE is still posted. The peer waits for that RESPONSE. A comm on the
	   connect side exists only after its CONNECT completed. So a CONNECT still posted
	   at teardown belongs to a connect() that NCCL did not finish. The drain does not
	   wait for it. */
	std::lock_guard guard(lock);
	return std::ranges::any_of(handshakes, [](const auto &entry) {
		return entry.second.acceptor && entry.second.send == send_state::posted;
	});
}

void manager::drain(void *ctx, int (*poll)(void *) noexcept) noexcept
{
	using namespace std::chrono_literals;
	using clock = std::chrono::steady_clock;
	using std::chrono::milliseconds;

	const unsigned long timeout_ms = ofi_nccl_cm_drain_timeout_ms();
	const auto start = clock::now();
	bool warned = false;
	for (auto wait = 10us; state->response_in_flight();) {
		/* A failed poll does not end the drain. The response completion can
		   be in the same CQ batch as an error for a closed comm. */
		int poll_ret = poll(ctx);
		if (poll_ret < 0 && !warned) {
			NCCL_OFI_WARN("CM: CQ poll failed during drain (%d), still waiting", poll_ret);
			warned = true;
		}
		/* The elapsed time is never negative, so the cast cannot wrap. The
		   compare is in ms, so a large timeout_ms cannot overflow. */
		const auto elapsed = std::chrono::duration_cast<milliseconds>(clock::now() - start);
		if (static_cast<unsigned long>(elapsed.count()) >= timeout_ms) {
			NCCL_OFI_WARN("CM: drain time used up, a connect response can be lost");
			return;
		}
		if (poll_ret > 0) {
			wait = 10us;
			continue;
		}
		std::this_thread::sleep_for(wait);
		wait = std::min(wait * 2, decltype(wait)(1000us));
	}
}

} /* namespace nccl_ofi_cm */
