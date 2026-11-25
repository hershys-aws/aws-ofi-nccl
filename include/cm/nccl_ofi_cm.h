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

/* Defined in cm/internal.h. The transport sees them only as incomplete
   types. */
class manager_state;
class handshake;
class listen_state;

/* Move-only handle to an object that the CM owns. Destroying the handle, or
   calling reset(), tells the CM that the transport no longer needs the object. */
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

	void reset() noexcept;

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

/* One connection in setup, on either side. manager::connect() and
   listener::accept() create it. */
class connection : public handle<handshake>
{
public:
	connection() = default;

	/* Post the CM message when it is not posted yet. Then return CM_CONN_COMPLETE,
	   CM_CONN_INCOMPLETE or a negative errno. Never blocks. */
	int test_ready() noexcept;

	/* The transport data from the peer. Accept side: valid after accept(). Connect
	   side: valid after test_ready() returns CM_CONN_COMPLETE. Valid until reset(). */
	std::span<const std::byte> peer_data() const noexcept;

	/* Accept side only. Call it once, before the first test_ready(). */
	void set_response_data(std::span<const std::byte> data) noexcept;

private:
	using handle::handle;
	friend class manager_state;
};

/* A listener. It queues incoming connect messages. */
class listener : public handle<listen_state>
{
public:
	listener() = default;

	/* The handle that NCCL delivers to the connect side out of band */
	nccl_net_ofi_conn_handle get_handle() const noexcept;

	/* Take the next queued connect message into out. out stays empty when none is
	   queued. Never blocks. Returns 0 or a negative errno. */
	int accept(connection &out) noexcept;

private:
	using handle::handle;
	friend class manager_state;
};

/* Connection manager, one for each transport endpoint. It owns all connection
   state. The transport holds only handles. */
class manager
{
public:
	/* Create the CM endpoint. Post the rx buffers. Can throw. data_size is the size
	   of the transport data in each CM message. */
	manager(nccl_net_ofi_domain_t &domain, nccl_net_ofi_ep_t &ep, size_t data_size);

	~manager();

	manager(const manager &) = delete;
	manager &operator=(const manager &) = delete;

	int listen(listener &out) noexcept;

	int connect(const nccl_net_ofi_conn_handle &peer, std::span<const std::byte> data,
		    connection &out) noexcept;

	/* Poll until no connect response is posted, or until OFI_NCCL_CM_DRAIN_TIMEOUT_MS
	   expires. Runs under auto and manual progress. Sleeps between polls. */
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

	std::unique_ptr<manager_state> state;
};

} /* namespace nccl_ofi_cm */

#endif /* NCCL_OFI_CM_H_ */
