/*
 * Copyright (c) 2025-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_CM_H_
#define NCCL_OFI_CM_H_

#include <cstddef>
#include <memory>
#include <span>
#include <utility>

#include "nccl_ofi.h"

const static int CM_CONN_COMPLETE = 1;
const static int CM_CONN_INCOMPLETE = 0;

namespace nccl_ofi_cm {

/* cm/internal.h defines them. The transport sees them only as incomplete
   types. */
class manager_state;
class handshake;
class listen_state;

/**
 * @brief	Move-only handle to an object that the CM owns
 *
 * The handle does not own the object. The CM keeps the object alive while a handle
 * refers to it. The destructor or reset() tells the CM that the transport no longer
 * needs the object. The CM frees the object when nothing else needs it. A handle
 * must not outlive its manager.
 */
template <typename T>
class handle
{
public:
	handle() = default;

	handle(handle &&other) noexcept : p(std::exchange(other.p, nullptr))
	{
	}

	handle &operator=(handle &&other) noexcept
	{
		if (this != &other) {
			reset();
			p = std::exchange(other.p, nullptr);
		}
		return *this;
	}

	handle(const handle &) = delete;
	handle &operator=(const handle &) = delete;

	~handle()
	{
		reset();
	}

	/**
	 * @brief	Release the object
	 *
	 * The CM frees a handshake when two conditions hold. No handle holds it. Its send
	 * is not posted. The CM removes a listener at once. reset() on an empty handle
	 * does nothing.
	 */
	void reset() noexcept;

	/** @return	true when this handle refers to an object. */
	explicit operator bool() const
	{
		return p != nullptr;
	}

protected:
	explicit handle(T *ptr) : p(ptr)
	{
	}

	/* The CM keeps *p alive until this handle releases it. */
	T *p = nullptr;
};

/**
 * @brief	One connection in setup, on either side
 *
 * manager::connect() creates it on the connect side. listener::accept() creates it
 * on the accept side. The transport resets it when the connection is complete. It
 * also resets it when it destroys the comm. The CM keeps the handshake behind it
 * while its send is posted.
 */
class connection : public handle<handshake>
{
public:
	connection() = default;

	/**
	 * @brief	Test whether the connection is complete
	 *
	 * It posts the CM message when the message is not posted yet. It never blocks.
	 *
	 * The accept side with auto progress is complete when the RESPONSE is posted.
	 * The accept side with manual progress is complete when the RESPONSE is complete.
	 * The connect side is complete when two conditions hold. The CONNECT is complete.
	 * The CM has the RESPONSE.
	 *
	 * @return	CM_CONN_COMPLETE (1): the connection is complete.
	 *		CM_CONN_INCOMPLETE (0): not complete. Call again later.
	 *		a negative error code: a Libfabric error code. The error of
	 *		the send completion comes back here.
	 */
	int test_ready() noexcept;

	/**
	 * @brief	The transport data from the peer
	 *
	 * On the accept side, the data is valid when accept() returns this connection.
	 * On the connect side, the data is valid when test_ready() returns
	 * CM_CONN_COMPLETE. The memory belongs to the CM. It is valid until reset().
	 */
	std::span<const std::byte> peer_data() const noexcept;

	/**
	 * @brief	Set the transport data of the RESPONSE
	 *
	 * Only the accept side calls it. Call it once, before the first test_ready().
	 *
	 * @param	data: data_size bytes. data_size is the manager constructor argument.
	 */
	void set_response_data(std::span<const std::byte> data) noexcept;

private:
	using handle::handle;
	friend class manager_state;
};

/**
 * @brief	A listener. It queues the CONNECT messages that arrive for it.
 *
 * reset() removes the listener. dispatch() then discards a CONNECT for its id.
 */
class listener : public handle<listen_state>
{
public:
	listener() = default;

	/**
	 * @brief	Obtain the handle associated with this listener
	 *
	 * The caller (transport) returns this handle to NCCL (see the handle argument of
	 * NCCL's listen/connect APIs). NCCL delivers it out of band to the connect side.
	 */
	nccl_net_ofi_conn_handle get_handle() const noexcept;

	/**
	 * @brief	Accept the next queued CONNECT
	 *
	 * It moves a new connection into out. out stays empty when no CONNECT is queued.
	 * It never blocks. The CONNECT stays queued when an allocation fails. So the
	 * caller can try again.
	 *
	 * @param	out: receives the connection
	 * @return	0, or a negative errno
	 */
	int accept(connection &out) noexcept;

private:
	using handle::handle;
	friend class manager_state;
};

/**
 * @brief	Connection manager. One for each transport endpoint.
 *
 * The CM creates its own Libfabric endpoint. It binds that endpoint to the CQ of the
 * transport endpoint (nccl_net_ofi_ep_t::get_ofi_cq_for_cm()). Each CM send and
 * receive has a nccl_net_ofi_context. The transport's CQ loop delivers the
 * completions to the CM handlers through that context.
 *
 * The CM owns every handshake, listener and receive buffer. The transport holds only
 * handles (connection, listener). A handle must not outlive the manager. Reset or
 * destroy every handle before the manager.
 */
class manager
{
public:
	/**
	 * @brief	Create the CM endpoint and post the receive buffers
	 *
	 * It throws std::runtime_error when it cannot create the endpoint or its address.
	 * It also throws std::runtime_error when OFI_NCCL_CM_NUM_RX_BUFFERS is invalid. It
	 * throws std::bad_alloc when it cannot allocate a buffer.
	 *
	 * @param	domain: the domain of the CM endpoint
	 * @param	ep: the transport endpoint that owns the CQ
	 * @param	data_size: size of the transport data in each CM message
	 */
	manager(nccl_net_ofi_domain_t &domain, nccl_net_ofi_ep_t &ep, size_t data_size);

	/**
	 * @brief	Close the CM endpoint and free all CM state
	 *
	 * Call drain() first when a RESPONSE can still be posted. Reset or destroy every
	 * handle before the destructor runs.
	 */
	~manager();

	manager(const manager &) = delete;
	manager &operator=(const manager &) = delete;

	/**
	 * @brief	Create a listener
	 *
	 * @return	the new listener. It throws std::bad_alloc when the CM cannot allocate it.
	 */
	listener listen();

	/**
	 * @brief	Start a connection to the listener that peer names
	 *
	 * It creates the handshake. It fills the CONNECT. The first test_ready() posts
	 * the CONNECT.
	 *
	 * @param	peer: the handle from the peer's listener::get_handle()
	 * @param	data: data_size bytes of transport data for the CONNECT
	 * @param	out: receives the connection
	 * @return	0, or a negative errno
	 */
	int connect(const nccl_net_ofi_conn_handle &peer, std::span<const std::byte> data,
		    connection &out) noexcept;

	/**
	 * @brief	Wait for the posted connect responses
	 *
	 * With auto progress, accept() returns a comm as soon as the RESPONSE is posted.
	 * The last comm close can then destroy the endpoint. fi_close() can discard the
	 * posted RESPONSE. The peer then waits in connect() forever. The drain polls the
	 * CQ until no RESPONSE is posted, or until OFI_NCCL_CM_DRAIN_TIMEOUT_MS passes.
	 * It sleeps between polls. It does not hold the CM lock while it polls. Call it
	 * from the endpoint destructor, before ~manager. It works with auto progress. It
	 * also works with manual progress.
	 *
	 * @param	progress: a noexcept callable that polls the CQ once. A negative
	 *		return is an error. It does not end the drain. A positive return
	 *		resets the sleep to its minimum.
	 */
	template <typename F>
	void drain(F progress) noexcept
	{
		drain(&progress, [](void *p) noexcept -> int {
			return (*static_cast<F *>(p))();
		});
	}

private:
	/* The drain loop. poll(ctx) is the progress callable. */
	void drain(void *ctx, int (*poll)(void *) noexcept) noexcept;

	/* Private CM state (cm/internal.h). The pointer keeps the CM types out of the
	   transport headers. */
	std::unique_ptr<manager_state> state;
};

} /* namespace nccl_ofi_cm */

#endif /* NCCL_OFI_CM_H_ */
