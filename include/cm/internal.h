/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef CM_INTERNAL_H_
#define CM_INTERNAL_H_

#include <deque>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "cm/nccl_ofi_cm.h"
#include "cm/nccl_ofi_cm_resources.h"
#include "cm/nccl_ofi_cm_types.h"

/* Only the CM includes this file. */

namespace nccl_ofi_cm {

enum class send_state { unsent, posted, complete };

/* One connection in setup, on either side. It is also the CQ context of its
   one send: the connect message or the connect response. */
class handshake : public nccl_net_ofi_context
{
public:
	handshake(manager_state &st, uint64_t id_arg, bool acceptor_arg,
		  fi_addr_t peer_addr_arg, msg_ptr msg_arg)
		: state(st), id(id_arg), acceptor(acceptor_arg), peer_addr(peer_addr_arg),
		  msg(std::move(msg_arg))
	{
	}

	int handle_cq_entry(nccl_net_ofi_ep_t &ep, struct fi_cq_entry *cq_entry,
			    uint16_t rail_id) REQUIRES(ep.ep_lock) override;
	int handle_error_entry(nccl_net_ofi_ep_t &ep, struct fid_cq *cq,
			       struct fi_cq_err_entry *err_entry,
			       uint16_t rail_id) REQUIRES(ep.ep_lock) override;

	nccl_ofi_cm_conn_msg &msg_body()
	{
		return *static_cast<nccl_ofi_cm_conn_msg *>(msg->ptr);
	}

	manager_state &state;
	const uint64_t id;
	const bool acceptor;
	const fi_addr_t peer_addr;
	msg_ptr msg;
	std::vector<std::byte> peer_data;

	/* The CM frees the handshake when !held && send != posted */
	bool held = true;
	send_state send = send_state::unsent;
	/* Connect side */
	bool response_received = false;
	int error = 0;
};

/* A connect message waits here until accept() processes it */
struct pending_connect {
	fi_addr_t peer_addr;
	uint64_t peer_id;
	std::vector<std::byte> peer_data;
};

class listen_state
{
public:
	listen_state(manager_state &st, uint64_t id_arg) : state(st), id(id_arg)
	{
	}

	manager_state &state;
	const uint64_t id;
	std::deque<pending_connect> queue;
};

/* One rx buffer. It is also the CQ context of its receive. */
class recv_buffer : public nccl_net_ofi_context
{
public:
	recv_buffer(manager_state &st, msg_ptr msg_arg) : state(st), msg(std::move(msg_arg))
	{
	}

	int handle_cq_entry(nccl_net_ofi_ep_t &ep, struct fi_cq_entry *cq_entry,
			    uint16_t rail_id) REQUIRES(ep.ep_lock) override;
	int handle_error_entry(nccl_net_ofi_ep_t &ep, struct fid_cq *cq,
			       struct fi_cq_err_entry *err_entry,
			       uint16_t rail_id) REQUIRES(ep.ep_lock) override;

	manager_state &state;
	msg_ptr msg;
	bool posted = false;
};

/* All CM state. One lock protects it. Each public method takes the lock, except
   get_handle(). The private methods expect the caller to hold it. */
class manager_state
{
public:
	manager_state(nccl_net_ofi_domain_t &domain, nccl_net_ofi_ep_t &transport_ep,
		      size_t data_size);
	~manager_state();

	int listen(listener &out);
	int connect(const nccl_net_ofi_conn_handle &peer, std::span<const std::byte> data,
		    connection &out);
	int accept(listen_state &ls, connection &out);
	void set_response_data(handshake &hs, std::span<const std::byte> data);
	int test_ready(handshake &hs);
	void release(handshake &hs);
	void release(listen_state &ls);
	nccl_net_ofi_conn_handle get_handle(const listen_state &ls);
	bool response_in_flight();

	/* CQ handlers */
	void on_send_done(handshake &hs, int err);
	void on_recv(recv_buffer &buf);
	void on_recv_error(recv_buffer &buf);

private:
	handshake &new_handshake(bool acceptor, fi_addr_t peer_addr) REQUIRES(lock);
	void release_if_unused(handshake &hs) REQUIRES(lock);
	void dispatch(const nccl_ofi_cm_conn_msg &m) REQUIRES(lock);
	void post_recv(recv_buffer &buf) REQUIRES(lock);
	void retry_recvs() REQUIRES(lock);

	size_t msg_size() const
	{
		return sizeof(nccl_ofi_cm_conn_msg) + data_size;
	}

	std::mutex lock;

	/* Declaration order matters. buff_mgr registers its buffers with ep.
	   The containers return their buffers before the destructors of buff_mgr and ep run. */
	endpoint ep;
	const size_t data_size;
	conn_msg_buffer_manager buff_mgr;
	cm_ep_addr ep_addr;

	/* Ids of listeners and handshakes. Never reused. */
	uint64_t next_id;

	/* Node-based containers. An element does not move, so its address
	   is a valid CQ context and a valid handle target. */
	std::unordered_map<uint64_t, handshake> handshakes;
	std::unordered_map<uint64_t, listen_state> listeners;
	std::deque<recv_buffer> recv_buffers;
};

} /* namespace nccl_ofi_cm */

#endif /* CM_INTERNAL_H_ */
