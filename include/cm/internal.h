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

/* Only the CM includes this file.

   How the CM works
   ----------------
   One manager_state for each transport endpoint owns every handshake, listener and
   receive buffer. The transport holds handles (cm/nccl_ofi_cm.h). The transport never
   deletes a CM object.

   A handshake has one send: the CONNECT message on the connect side, or the RESPONSE
   on the accept side. The handshake object is the CQ context of that send.

   The CM frees a handshake when two conditions hold. No handle holds it. Its send is
   not posted. A posted send must complete first. An unsent send needs no completion.
   release_if_unused() is the only place that frees a handshake.

   Handshake lifecycle. held is true while a handle refers to the handshake. send is
   the state of its send.

       connect() / accept()
               |
               v
        held, unsent ---- send posted ----> held, posted ---- completion ----> held, complete
               |                                  |                                   |
          handle reset                       handle reset                        handle reset
               |                                  v                                   |
               v                          not held, posted                            v
             freed                                |                                 freed
                                              completion
                                                  v
                                                freed

   Ready rule. The connect side is ready when two conditions hold. Its CONNECT is
   complete. response_received is true. The accept side with auto progress is ready
   when its RESPONSE is posted. The accept side with manual progress is ready when its
   RESPONSE is complete. See test_ready().

   Locks. One lock protects all CM state. Every public manager_state method takes lock,
   except get_handle(). The private methods expect the caller to hold it. The CQ handlers
   run under the transport's ep_lock. Then they take lock. The transport releases some
   handles without ep_lock, for example in the deferred comm close of rdma. So the CM
   needs its own lock. The CM never takes ep_lock. It never calls the transport while it
   holds lock. So the order ep_lock -> lock cannot invert.

   Teardown. The endpoint destructor calls manager::drain() before it destroys the CM.
   An aborted endpoint skips the drain. The drain polls the CQ until no RESPONSE is
   posted, or until OFI_NCCL_CM_DRAIN_TIMEOUT_MS passes. It does not hold lock while it
   polls. Then ~manager_state runs. It closes the CM endpoint, except with
   FI_MR_ENDPOINT (see its comment). The container destructors return the buffers to
   buff_mgr. */

namespace nccl_ofi_cm {

/* The state of a handshake's one send. Libfabric reads the message buffer while the
   send is posted. So the CM frees a handshake only when its send is not posted. */
enum class send_state { unsent, posted, complete };

/* One connection in setup, on either side. It is also the CQ context of its
   one send: the CONNECT or the RESPONSE. */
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
	/* The CM never reuses an id. On the connect side, the RESPONSE returns this id
	   in its remote_id. */
	const uint64_t id;
	/* accept() makes a handshake with acceptor = true. It sends the RESPONSE.
	   connect() makes one with acceptor = false. It sends the CONNECT. */
	const bool acceptor;
	/* The Libfabric address of the peer CM endpoint. */
	const fi_addr_t peer_addr;
	/* The one message of this handshake. Libfabric reads it while send == posted. */
	msg_ptr msg;
	/* The peer's transport data. On the accept side, accept() takes it from the queued
	   CONNECT. On the connect side, dispatch() copies it from the RESPONSE. */
	std::vector<std::byte> peer_data;

	/* A handle refers to this handshake until the transport resets it. */
	bool held = true;
	send_state send = send_state::unsent;
	/* Connect side only. dispatch() sets it when the RESPONSE arrives. */
	bool response_received = false;
	/* The error of the send completion, or 0. test_ready() returns it. */
	int error = 0;
};

/* A CONNECT waits here until accept() takes it. It holds no receive buffer. dispatch()
   copies the transport data out of the receive buffer. */
struct pending_connect {
	fi_addr_t peer_addr;
	uint64_t peer_id;
	std::vector<std::byte> peer_data;
};

/* One listener. get_handle() puts the id in the NCCL handle. Each CONNECT for this
   listener has the id in remote_id. */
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

/* One receive buffer. It is also the CQ context of its receive. */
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

/* All CM state of one transport endpoint. See the overview at the top of this file
   for the lock rules and the handshake lifecycle. */
class manager_state
{
public:
	manager_state(nccl_net_ofi_domain_t &domain, nccl_net_ofi_ep_t &transport_ep,
		      size_t data_size);
	~manager_state();

	listener listen();
	int connect(const nccl_net_ofi_conn_handle &peer, std::span<const std::byte> data,
		    connection &out);
	int accept(listen_state &ls, connection &out);
	void set_response_data(handshake &hs, std::span<const std::byte> data);
	int test_ready(handshake &hs);
	void release(handshake &hs);
	void release(listen_state &ls);
	nccl_net_ofi_conn_handle get_handle(const listen_state &ls);
	bool response_in_flight();

	/* CQ handlers. */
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

	/* Declaration order matters. buff_mgr registers its buffers with ep. */
	endpoint ep;
	const size_t data_size;
	conn_msg_buffer_manager buff_mgr;
	cm_ep_addr ep_addr;

	/* Ids of listeners and handshakes. The CM never reuses one. */
	uint64_t next_id;

	/* Node-based containers. An element does not move. So its address is a valid CQ
	   context. It is also a valid handle target. The destructors of these containers
	   return the buffers to buff_mgr. So they must run before ~buff_mgr. Keep them
	   last. */
	std::unordered_map<uint64_t, handshake> handshakes;
	std::unordered_map<uint64_t, listen_state> listeners;
	std::deque<recv_buffer> recv_buffers;
};

} /* namespace nccl_ofi_cm */

#endif /* CM_INTERNAL_H_ */
