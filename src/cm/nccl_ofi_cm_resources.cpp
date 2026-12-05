/*
 * Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
 */

#include "config.h"

#include "cm/nccl_ofi_cm_resources.h"

#include "nccl_ofi_ofiutils.h"

using namespace nccl_ofi_cm;


endpoint::endpoint(nccl_net_ofi_domain_t &domain, nccl_net_ofi_ep_t &ep) :
	ofi_domain(domain.get_ofi_domain_for_cm()),
	mr_key_pool(domain.mr_rkey_pool)
{
	fi_info *info = domain.get_device()->get_ofi_info_for_cm();
	ofi_cq_ptr &cq = ep.get_ofi_cq_for_cm();

	auto av_result = nccl_ofi_ofiutils_av_create(*(this->ofi_domain));
	if (OFI_UNLIKELY(av_result.is_failure())) {
		/* We can't return an error. If not caught, this is going to propagate up and
		 * eventually terminate the program, which may or may not be what we want.
		 * TODO revisit */
		throw std::runtime_error("endpoint: failed call to nccl_ofi_ofiutils_av_create");
	}
	this->av = std::move(av_result.resource);

	auto ep_result = nccl_ofi_ofiutils_ep_create(info, *(this->ofi_domain), this->av, cq);
	if (OFI_UNLIKELY(ep_result.is_failure())) {
		throw std::runtime_error("endpoint: failed call to nccl_ofi_ofiutils_ep_create");
	}
	this->ofi_ep = std::move(ep_result.resource);
}


endpoint::~endpoint()
{}


int endpoint::get_ep_address(void *address, size_t &addr_len)
{
	int ret = fi_getname(&ofi_ep->fid, address, &addr_len);
	if (ret == -FI_ETOOSMALL) {
		NCCL_OFI_WARN("Endpoint's address length (%zu) is larger than supplied buffer length",
			      addr_len);
	} else if (ret != 0) {
		NCCL_OFI_WARN("Call to fi_getname() failed with RC: %d, ERROR: %s",
			      ret, fi_strerror(-ret));
	}

	return ret;
}


fi_addr_t endpoint::av_insert_address(const void *address)
{
	fi_addr_t ret_addr;
	int ret = fi_av_insert(av.get(), address, 1, &ret_addr, 0, NULL);
	if (OFI_UNLIKELY(ret != 1)) {
		NCCL_OFI_WARN("CM: Unable to insert remote address into address vector "
			      "for device.");
		throw std::runtime_error("Failed call to fi_av_insert");
	}
	return ret_addr;
}


conn_msg_buffer_manager::conn_msg_buffer_manager(endpoint &_ep, size_t buffer_size) :
	ep(_ep)
{
	buff_fl = new nccl_ofi_freelist(buffer_size, 16, 16, 0, nullptr, nullptr, endpoint::reg_mr,
					endpoint::dereg_mr, &ep, 1, "Connection Message Buffer",
					true);
}


conn_msg_buffer_manager::~conn_msg_buffer_manager()
{
	delete buff_fl;
}


msg_ptr conn_msg_buffer_manager::allocate_conn_msg()
{
	nccl_ofi_freelist::fl_entry *entry = buff_fl->entry_alloc();
	if (entry == nullptr) {
		throw std::bad_alloc();
	}
	return msg_ptr(entry, msg_deleter{this});
}


#define MR_KEY_INIT_VALUE FI_KEY_NOTAVAIL

int endpoint::dereg_mr(void *handle_ptr)
{
	int ret = 0;
	auto handle = static_cast<mr_handle_t *>(handle_ptr);

	if (handle->ep->mr_key_pool->get_size() != 0 &&
			OFI_LIKELY(handle->mr_key != MR_KEY_INIT_VALUE)) {

		handle->ep->mr_key_pool->free_id(handle->mr_key);
	}

	delete handle;
	return ret;
}

int endpoint::reg_mr(void *ep_ptr, void *data, size_t size, void **mr_handle)
{
	int ret = 0;
	*mr_handle = nullptr;
	ofi_mr_result mr_result;
	auto ep = static_cast<endpoint *>(ep_ptr);

	struct fi_mr_attr mr_attr = {};
	struct iovec _iovec = {data, size};
	mr_attr.iov_count = 1;
	mr_attr.mr_iov = &_iovec;
	mr_attr.iface = FI_HMEM_SYSTEM;

	uint64_t regattr_flags = 0;

	/* Allocate cm memory registration handle */
	mr_handle_t *ret_handle = new mr_handle_t { {}, MR_KEY_INIT_VALUE, ep};

	mr_attr.access = FI_SEND | FI_RECV;

	if (ep->mr_key_pool->get_size() != 0) {
		size_t key = ep->mr_key_pool->allocate_id();
		if (OFI_UNLIKELY(key == FI_KEY_NOTAVAIL)) {
			NCCL_OFI_WARN("MR key allocation failed");
			ret = -ENOMEM;
			goto error;
		}
		ret_handle->mr_key = static_cast<uint64_t>(key);
		mr_attr.requested_key = ret_handle->mr_key;
	}

	mr_result = nccl_ofi_ofiutils_mr_regattr(*(ep->ofi_domain), &mr_attr, regattr_flags,
						 nccl_ofi_mr_reg_log_level::WARN);
	if (OFI_UNLIKELY(mr_result.is_failure())) {
		ret = mr_result.error_code;
		goto error;
	}
	ret_handle->mr = std::move(mr_result.resource);

	if (endpoint_mr) {
		ret = fi_mr_bind(ret_handle->mr.get(), &ep->ofi_ep->fid, 0);
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("CM: Unable to bind MR to EP. RC: %d, Error: %s",
				      ret, fi_strerror(-ret));
			goto error;
		}

		ret = fi_mr_enable(ret_handle->mr.get());
		if (OFI_UNLIKELY(ret != 0)) {
			NCCL_OFI_WARN("CM: Unable to enable MR. RC: %d, Error: %s",
				       ret, fi_strerror(-ret));
			goto error;
		}
	}

	*mr_handle = ret_handle;
	return 0;
error:
	if (ret_handle) {
		dereg_mr(ret_handle);
		ret_handle = nullptr;
	}
	*mr_handle = nullptr;
	return ret;
}

int endpoint::send(nccl_ofi_cm_conn_msg &conn_msg, size_t size, mr_handle_t &mr_handle,
		   fi_addr_t dest_addr, nccl_net_ofi_context &ctx)
{
	void *desc = fi_mr_desc(mr_handle.mr.get());

	struct iovec iov = {};
	iov.iov_base = &conn_msg;
	iov.iov_len = size;

	struct fi_msg msg = {};
	msg.msg_iov = &iov;
	msg.desc = &desc;
	msg.iov_count = 1;
	msg.addr = dest_addr;
	msg.context = &ctx.ofi_ctx;

	/* fi_cq(3): FI_TRANSMIT_COMPLETE completes after delivery to the peer endpoint */
	ssize_t ret = fi_sendmsg(ofi_ep.get(), &msg, FI_COMPLETION | FI_TRANSMIT_COMPLETE);
	if (ret != 0 && ret != -FI_EAGAIN) {
		NCCL_OFI_WARN("Error in call to fi_sendmsg. RC: %zd, Error: %s",
				ret, fi_strerror(-ret));
		return static_cast<int>(ret);
	}

	return static_cast<int>(ret);
}

int endpoint::recv(nccl_ofi_cm_conn_msg &conn_msg, size_t size, mr_handle_t &mr_handle,
		   nccl_net_ofi_context &ctx)
{
	void *desc = fi_mr_desc(mr_handle.mr.get());

	ssize_t ret = fi_recv(ofi_ep.get(), &conn_msg, size, desc,
			      FI_ADDR_UNSPEC, &ctx.ofi_ctx);
	if (ret != 0 && ret != -FI_EAGAIN) {
		NCCL_OFI_WARN("Error posting rx buffer. RC: %zd, Error: %s",
			      ret, fi_strerror(-ret));
		return static_cast<int>(ret);
	}

	return static_cast<int>(ret);
}


void endpoint::close_ofi_ep()
{
	if (!ofi_ep.get()) {
		NCCL_OFI_WARN("ep was already closed");
		return;
	}
	ofi_ep.reset();
}
