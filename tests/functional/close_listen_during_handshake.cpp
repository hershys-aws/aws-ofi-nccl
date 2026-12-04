/*
 * Copyright (c) 2026 Amazon.com, Inc. or its affiliates. All rights reserved.
 */

/* Tests that the accept side can close its listen comm while its connect response is
   still posted. EFA only: the sendrecv listen close keeps a receive comm in setup. */

#include "config.h"

#include <array>
#include <chrono>
#include <cstdlib>
#include <thread>

#include "functional_test.h"

class CloseListenDuringHandshakeTest : public TestScenario {
public:
	/* close_last_arg: the closed listen comm is the last comm, so its close destroys
	   the endpoint. Otherwise a second listen comm stays open and polls the CQ. */
	CloseListenDuringHandshakeTest(std::string &&scenario_name,
				       bool close_last_arg,
				       size_t num_iterations)
	    : TestScenario(std::move(scenario_name), 0, num_iterations), close_last(close_last_arg)
	{
	}

	/* setup() makes no connection. run() makes and closes them. */
	void setup(ThreadContext &ctx) override
	{
		MPI_Comm_rank(ctx.thread_comm, &ctx.rank);
		ctx.peer_rank = (ctx.rank == 0) ? 1 : 0;
	}

	void run(ThreadContext &ctx) override
	{
		constexpr int dev = 0;
		std::array<std::array<char, NCCL_NET_HANDLE_MAXSIZE>, 2> handles = {};
		int token = 0;

		if (ctx.rank == 1) {
			std::array<void *, 2> lcomms = {};
			void *rcomm = nullptr;
			test_nccl_net_device_handle_t *rhandle = nullptr;

			/* The listen comms come from one thread, so they share one
			   endpoint and one CQ. */
			OFINCCLTHROW(ext_net->listen(net_ctx, dev, handles[0].data(), &lcomms[0]));
			if (!close_last) {
				OFINCCLTHROW(ext_net->listen(
					net_ctx, dev, handles[1].data(), &lcomms[1]));
			}
			MPITHROW(MPI_Send(handles[0].data(),
					  handles[0].size(),
					  MPI_CHAR,
					  ctx.peer_rank,
					  0,
					  ctx.thread_comm));

			/* Wait until the peer calls connect() */
			MPITHROW(MPI_Recv(&token,
					  1,
					  MPI_INT,
					  ctx.peer_rank,
					  0,
					  ctx.thread_comm,
					  MPI_STATUS_IGNORE));
			std::this_thread::sleep_for(std::chrono::milliseconds(500));

			/* One call. It posts the connect response. It returns NULL. */
			OFINCCLTHROW(ext_net->accept(lcomms[0], &rcomm, &rhandle));
			if (rcomm != nullptr) {
				NCCL_OFI_WARN("accept() returned a comm: the plugin is not in "
					      "manual progress");
				MPI_Abort(MPI_COMM_WORLD, 1);
			}

			if (close_last) {
				/* Destroys the receive comm while the response is still posted.
				   This last close also destroys the endpoint. */
				OFINCCLTHROW(ext_net->closeListen(lcomms[0]));
			} else {
				/* Wait until the peer receives the response. The send
				   completion is then in our CQ, unread. */
				MPITHROW(MPI_Recv(&token,
						  1,
						  MPI_INT,
						  ctx.peer_rank,
						  0,
						  ctx.thread_comm,
						  MPI_STATUS_IGNORE));

				/* Destroys the receive comm while the response is still
				   posted */
				OFINCCLTHROW(ext_net->closeListen(lcomms[0]));

				/* Polls the CQ. This delivers the send completion of the
				   response. */
				OFINCCLTHROW(ext_net->accept(lcomms[1], &rcomm, &rhandle));
				if (rcomm != nullptr) {
					NCCL_OFI_WARN("accept() on the idle listen comm returned "
						      "a comm");
					MPI_Abort(MPI_COMM_WORLD, 1);
				}

				/* Last close destroys the endpoint */
				OFINCCLTHROW(ext_net->closeListen(lcomms[1]));
			}
		} else {
			void *scomm = nullptr;
			test_nccl_net_device_handle_t *shandle = nullptr;

			MPITHROW(MPI_Recv(handles[0].data(),
					  handles[0].size(),
					  MPI_CHAR,
					  ctx.peer_rank,
					  0,
					  ctx.thread_comm,
					  MPI_STATUS_IGNORE));

			/* One call. It posts the connect message, unless the send returns
			   -FI_EAGAIN. */
			OFINCCLTHROW(ext_net->connect(
				net_ctx, dev, handles[0].data(), &scomm, &shandle));
			MPITHROW(MPI_Send(&token, 1, MPI_INT, ctx.peer_rank, 0, ctx.thread_comm));

			/* Fail instead of waiting forever. Abort, because the peer
			   waits in MPI_Recv() or MPI_Barrier(). */
			auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
			while (scomm == nullptr) {
				OFINCCLTHROW(ext_net->connect(
					net_ctx, dev, handles[0].data(), &scomm, &shandle));
				if (scomm == nullptr &&
				    std::chrono::steady_clock::now() > deadline) {
					NCCL_OFI_WARN("connect() did not complete");
					MPI_Abort(MPI_COMM_WORLD, 1);
				}
			}
			if (!close_last) {
				MPITHROW(MPI_Send(
					&token, 1, MPI_INT, ctx.peer_rank, 0, ctx.thread_comm));
			}

			OFINCCLTHROW(ext_net->closeSend(scomm));
		}

		MPITHROW(MPI_Barrier(ctx.thread_comm));
	}

	void teardown(ThreadContext &) override
	{
	}

private:
	const bool close_last;
};

int main(int argc, char *argv[])
{
	/* Manual progress: accept() returns NULL while the response is posted.
	   Overwrite any value from the job environment. */
	setenv("OFI_NCCL_PROGRESS_MODEL", "MANUAL", 1);

	TestSuite suite;
	CloseListenDuringHandshakeTest poll_test("Close Listen During Handshake Test", false, 5);
	CloseListenDuringHandshakeTest last_test(
		"Close Last Listen During Handshake Test", true, 5);
	suite.add(&poll_test);
	suite.add(&last_test);
	return suite.run_all();
}
