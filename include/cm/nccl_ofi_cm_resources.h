/*
 * Copyright (c) 2025-2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#ifndef NCCL_OFI_CM_RESOURCES_H_
#define NCCL_OFI_CM_RESOURCES_H_

#include <rdma/fabric.h>

#include <memory>
#include <stdexcept>

#include "cm/nccl_ofi_cm_types.h"

#include "nccl_ofi_freelist.h"
#include "ofi/resource_wrapper.h"

namespace nccl_ofi_cm {

/**
 * Encapsulates a Libfabric endpoint for use with the CM
 *
 * Also encapsulates other OFI resources -- domain (from transport)
 * and av
 */
class endpoint
{
public:
	/* Memory registration handle */
	class mr_handle_t {
	public:
		/* Default constructor */
		mr_handle_t() = default;

		/* Member-wise constructor. C++20 no longer treats a class with any
		   user-declared constructor as an aggregate, so callers can no longer
		   brace-initialize the members directly. */
		mr_handle_t(ofi_mr_ptr mr_arg, uint64_t mr_key_arg, endpoint *ep_arg)
			: mr(std::move(mr_arg)), mr_key(mr_key_arg), ep(ep_arg) {}

		/* Move constructor and assignment */
		mr_handle_t(mr_handle_t&&) = default;
		mr_handle_t& operator=(mr_handle_t&&) = default;

		/* Delete copy operations since smart pointers are non-copyable */
		mr_handle_t(const mr_handle_t&) = delete;
		mr_handle_t& operator=(const mr_handle_t&) = delete;

		ofi_mr_ptr mr;
		uint64_t mr_key;
		endpoint *ep;
	};

	/**
	 * Construct a new endpoint
	 *
	 * @param domain:
	 *      OFI domain against which to construct this ep
	 *
	 * @param ep:
	 * 	plugin endpoint object holding the CQ required for CM
	 */
	endpoint(nccl_net_ofi_domain_t &domain, nccl_net_ofi_ep_t &ep);
	
	/* Move constructor and assignment */
	endpoint(endpoint&&) = default;
	endpoint& operator=(endpoint&&) = default;

	/* Delete copy operations since smart pointers are non-copyable */
	endpoint(const endpoint&) = delete;
	endpoint& operator=(const endpoint&) = delete;

	/**
	 * Destructor. Closes OFI endpoint if not already closed, as well as
	 * other resources
	 */
	~endpoint();

	/**
	 * Get this endpoint's address
	 */
	int get_ep_address(void *address, size_t &addr_len);

	/**
	 * Insert an address into the associated av, returning a handle to the
	 * new address
	 */
	fi_addr_t av_insert_address(const void *address);

	/**
	 * Post a send with the flags FI_COMPLETION | FI_TRANSMIT_COMPLETE. The
	 * completion comes after delivery to the peer endpoint (fi_cq(3)).
	 *
	 * @param ctx: the CQ context of the operation
	 */
	int send(nccl_ofi_cm_conn_msg &conn_msg, size_t size, mr_handle_t &mr_handle,
		 fi_addr_t dest_addr, nccl_net_ofi_context &ctx);

	/**
	 * Post a recv to the endpoint, with given parameters
	 *
	 * @param ctx: the CQ context of the operation
	 */
	int recv(nccl_ofi_cm_conn_msg &conn_msg, size_t size, mr_handle_t &mr_handle,
		 nccl_net_ofi_context &ctx);

	/**
	 * Close associated ofi_ep, while leaving other resources open
	 */
	void close_ofi_ep();

	/* Menory registration/deregistration. Note: these functions are static
	   to be usable with the freelist interface */
	static int reg_mr(void *ep_ptr, void *data, size_t size, void **mr_handle);

	static int dereg_mr(void *handle_ptr);
private:
	/* Input to CM */
	ofi_domain_ptr *ofi_domain;
	nccl_ofi_idpool_t *mr_key_pool;

	/* Created by CM */
	ofi_av_ptr av;
	ofi_ep_ptr ofi_ep;
};

/**
 * An interface used by the CM code to allocate registered buffers to send and
 * receive connect messages
 *
 * Implemented using a nccl_ofi_freelist_t
 */
class conn_msg_buffer_manager
{
public:
	/**
	 * Constructor; allocate and register pool of connection message buffers
	 */
	conn_msg_buffer_manager(endpoint &ep, size_t buffer_size);

	/**
	 * Destructor; release pool of buffers
	 */
	~conn_msg_buffer_manager();

	/* A buffer from this pool. Destroying it returns it to the pool. */
	class msg_deleter {
	public:
		void operator()(nccl_ofi_freelist::fl_entry *entry) const
		{
			mgr->buff_fl->entry_free(entry);
		}

		conn_msg_buffer_manager *mgr;
	};
	using msg_ptr = std::unique_ptr<nccl_ofi_freelist::fl_entry, msg_deleter>;

	/**
	 * Allocate a registered connect message from the freelist. The returned
	 * msg_ptr returns the buffer to the freelist when it is destroyed.
	 *
	 * Throws std::bad_alloc when the freelist cannot grow.
	 */
	msg_ptr allocate_conn_msg();

private:
	endpoint &ep;
	nccl_ofi_freelist *buff_fl;
};

using msg_ptr = conn_msg_buffer_manager::msg_ptr;

}

#endif /* NCCL_OFI_CM_RESOURCES_H_ */
