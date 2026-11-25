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

manager::manager(nccl_net_ofi_domain_t &domain, nccl_net_ofi_ep_t &ep, size_t data_size)
	: state(std::make_unique<manager_state>(domain, ep, data_size))
{
}

manager::~manager() = default;

int manager::listen(listener &out) noexcept
{
	try {
		return state->listen(out);
	} catch (const std::bad_alloc &) {
		return -ENOMEM;
	}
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
		post_recv(recv_buffers.emplace_back(*this, buff_mgr.get()));
	}
}

manager_state::~manager_state()
{
	/* Libfabric can use the buffers until fi_close() returns, so close the endpoint
	   first. With FI_MR_ENDPOINT the MRs must close first, so ep closes last instead. */
	if (!endpoint_mr) {
		ep.close_ofi_ep();
	}
}

void manager_state::release(handshake &hs)
{
	std::lock_guard guard(lock);
	hs.held = false;
	release_if_unused(hs);
}

void manager_state::release(listen_state &ls)
{
	/* Queued connect messages hold no buffers. dispatch() drops a later
	   connect message, because it finds no listener. */
	std::lock_guard guard(lock);
	listeners.erase(ls.id);
}

void manager_state::release_if_unused(handshake &hs)
{
	/* While the send is posted, Libfabric can still read hs.msg */
	if (!hs.held && hs.send != send_state::posted) {
		handshakes.erase(hs.id);
	}
}

handshake &manager_state::new_handshake(bool acceptor, fi_addr_t peer_addr)
{
	uint64_t id = next_id++;
	auto [it, inserted] = handshakes.try_emplace(id, *this, id, acceptor, peer_addr,
						     buff_mgr.get());
	assert(inserted);
	return it->second;
}

int manager_state::listen(listener &out)
{
	std::lock_guard guard(lock);
	uint64_t id = next_id++;
	auto [it, inserted] = listeners.try_emplace(id, *this, id);
	assert(inserted);
	out = listener(&it->second);
	return 0;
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

	/* The connect message stays queued until its handshake exists, so
	   an allocation failure loses nothing. */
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
			/* The next call tries again */
			return CM_CONN_INCOMPLETE;
		} else if (ret != 0) {
			return ret;
		}
		hs.send = send_state::posted;
	}

	bool ready;
	if (hs.acceptor) {
		/* Auto progress: ready once the response is posted, because NCCL in
		   shared-comm mode needs accept() to return a comm at that point. */
		ready = data_progress_auto || hs.send == send_state::complete;
	} else {
		ready = hs.send == send_state::complete && hs.response_received;
	}
	return ready ? CM_CONN_COMPLETE : CM_CONN_INCOMPLETE;
}

bool manager_state::response_in_flight()
{
	std::lock_guard guard(lock);
	return std::ranges::any_of(handshakes, [](const auto &entry) {
		return entry.second.acceptor && entry.second.send == send_state::posted;
	});
}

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
	/* test_ready() returns the error while a handle holds the handshake.
	   on_send_done() can free this object. */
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
	/* Do not log FI_ECANCELED. A provider can report it after an endpoint close. */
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

	/* Accept a response only for a connect side that still waits for one.
	   The CM never reuses an id, so a late response cannot reach another connection. */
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

} /* namespace nccl_ofi_cm */
