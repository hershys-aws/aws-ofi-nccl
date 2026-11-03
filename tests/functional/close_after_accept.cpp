/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

/* Tests that connect() completes when the accept side closes all of its comms right
   after accept() returns. One connect response is still in flight at that close. */

#include "config.h"

#include <array>
#include <chrono>
#include <cstdlib>
#include <thread>

#include "functional_test.h"

class CloseAfterAcceptTest : public TestScenario {
public:
	explicit CloseAfterAcceptTest(size_t num_iterations)
		: TestScenario("Close After Accept Test", 0, num_iterations) {}

	/* setup() makes no connection. run() makes the connections. Then run() closes them. */
	void setup(ThreadContext& ctx) override {
		MPI_Comm_rank(ctx.thread_comm, &ctx.rank);
		ctx.peer_rank = (ctx.rank == 0) ? 1 : 0;
	}

	void run(ThreadContext& ctx) override {
		constexpr int dev = 0;
		std::array<std::array<char, NCCL_NET_HANDLE_MAXSIZE>, NUM_CONNS> handles = {};

		if (ctx.rank == 1) {
			std::array<void *, NUM_CONNS> lcomms = {};
			std::array<void *, NUM_CONNS> rcomms = {};
			test_nccl_net_device_handle_t *rhandle = nullptr;

			for (size_t i = 0; i < NUM_CONNS; i++) {
				OFINCCLTHROW(ext_net->listen(net_ctx, dev, handles[i].data(), &lcomms[i]));
			}
			MPITHROW(MPI_Send(handles.data(), sizeof(handles), MPI_CHAR, ctx.peer_rank, 0,
					  ctx.thread_comm));

			for (size_t done = 0; done < NUM_CONNS;) {
				done = 0;
				for (size_t i = 0; i < NUM_CONNS; i++) {
					if (rcomms[i] == nullptr) {
						OFINCCLTHROW(ext_net->accept(lcomms[i], &rcomms[i], &rhandle));
					}
					done += (rcomms[i] != nullptr);
				}
			}

			/* Close at once. The last close destroys the endpoint. */
			for (size_t i = 0; i < NUM_CONNS; i++) {
				OFINCCLTHROW(ext_net->closeRecv(rcomms[i]));
				OFINCCLTHROW(ext_net->closeListen(lcomms[i]));
			}
		} else {
			std::array<void *, NUM_CONNS> scomms = {};
			test_nccl_net_device_handle_t *shandle = nullptr;

			MPITHROW(MPI_Recv(handles.data(), sizeof(handles), MPI_CHAR, ctx.peer_rank, 0,
					  ctx.thread_comm, MPI_STATUS_IGNORE));

			/* Call connect() once per connection. Do not poll for one second. */
			for (size_t i = 0; i < NUM_CONNS; i++) {
				OFINCCLTHROW(ext_net->connect(net_ctx, dev, handles[i].data(), &scomms[i],
							      &shandle));
			}
			std::this_thread::sleep_for(std::chrono::seconds(1));

			/* Fail instead of waiting forever for a lost response. Abort,
			   because the peer waits in MPI_Barrier(). */
			auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
			for (size_t done = 0; done < NUM_CONNS;) {
				done = 0;
				for (size_t i = 0; i < NUM_CONNS; i++) {
					if (scomms[i] == nullptr) {
						OFINCCLTHROW(ext_net->connect(net_ctx, dev, handles[i].data(),
									      &scomms[i], &shandle));
					}
					done += (scomms[i] != nullptr);
				}
				if (done < NUM_CONNS && std::chrono::steady_clock::now() > deadline) {
					NCCL_OFI_WARN("connect() did not complete after the peer closed");
					MPI_Abort(MPI_COMM_WORLD, 1);
				}
			}

			for (size_t i = 0; i < NUM_CONNS; i++) {
				OFINCCLTHROW(ext_net->closeSend(scomms[i]));
			}
		}

		MPITHROW(MPI_Barrier(ctx.thread_comm));
	}

	void teardown(ThreadContext&) override {}

private:
	static constexpr size_t NUM_CONNS = 2;
};

int main(int argc, char* argv[])
{
	/* One CM rx buffer, so that the second connect response must wait */
	setenv("OFI_NCCL_CM_NUM_RX_BUFFERS", "1", 0);

	TestSuite suite;
	CloseAfterAcceptTest test(5);
	suite.add(&test);
	return suite.run_all();
}
