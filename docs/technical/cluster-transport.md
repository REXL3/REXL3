# Cluster transport

This page explains how REXL3 serves one model across two GB10 machines: what each machine holds, what crosses the
network, how the two processes agree before they serve, and why the output is the same as on one machine. The user
steps are on the two-node setup page.

## The shape of a group

A two-node profile runs one `rexl3-serve` process per machine. Together they are a tensor-parallel group of two
ranks.

| | Rank 0 (leader) | Rank 1 (follower) |
| --- | --- | --- |
| HTTP API, scheduler, sampling | Yes | No |
| Vision tower (when the profile takes images) | Yes | No |
| Its share of the weights | Yes | Yes |
| Runs every model call | Yes, and sends each one first | Yes, in the order received |

`rexl3-cluster` is the operator side. From one cluster file it builds the exact command line for each rank, starts
rank 0 and rank 1 over SSH, waits for the group to be ready, reports status and stops the group. The launcher of a
two-node bundle writes that cluster file from your site file and calls `rexl3-cluster` for you.

Two ranks are what the released profiles serve and what is verified. Parts of the code are written for more ranks;
no profile uses more than two.

## What is split and what is replicated

The rule for every family: every value is computed with the same kernels and the same order of arithmetic as on one
machine. A value is either computed whole by one rank and handed to the other, or, where a sum is divided between the
ranks, the two parts are added in the order one machine adds them (see the next section). Weights that are small, or
whose results every rank needs anyway, are replicated: every rank holds them and computes them in full.

| Family | Split across the two ranks | Replicated on both |
| --- | --- | --- |
| GLM-5.3 (and RED-SNOW) | The routed experts of each MoE layer and of the drafter's layer: each rank owns half and reads only its half. By default also: half the heads of the linear-attention layers; at decode, half the heads of the latent-attention layers and half of the shared expert's inner width; half the head's vocabulary | The router, the attention indexer, the dense layers, the latent-attention layers and the shared expert during prefill, the embedding. Each rank's disk holds the whole pack |
| DeepSeek-V4.1 | The routed experts of each MoE layer and of the drafter's layers (half each); the attention query heads and the matching output rows (half each) | The router, the shared expert, the latent attention path and its cache, the compressors and indexers, the n-gram tables, the embedding and the head |
| Nemotron-3.5 | Large linear layers by output column, at 128-column tiles; the routed experts (half each); the head's rows | Norms, the state-space mixer's recurrent state, the router, attention kernels and the cache |

The released two-node profiles are GLM-5.3-Flash, RED-SNOW-5.3-Flash and DeepSeek-V4.1-Flash. The model and profile
page lists them.

## Why the output equals one machine's

Three kinds of combine keep every value as one machine computes it.

- **Disjoint parts.** A rank computes only its own values (its experts' outputs, its heads, its columns, its half of
  the vocabulary). The ranks then either swap the bytes of their parts, or each fills the other's places with an exact
  negative zero and the two buffers are summed. Because negative zero is the identity of floating-point addition,
  `x + (-0.0)` is `x`, bit for bit, for every `x`, so that sum is exact in any order. The weighted sum of a token's
  expert outputs (the MoE combine) is not divided: it runs after this exchange, on every rank, over all of the token's
  expert outputs, in the same slot order as on one machine.
- **Partial sums cut where one machine cuts them.** Where GLM divides a projection along its inner dimension (the
  output projection of the attention heads a rank owns, and at decode the shared expert's down projection), the cut
  falls on the boundaries at which one machine's kernel already splits that sum into partial sums. One machine adds
  those partials in a fixed order; the group gathers both ranks' partials and adds them in that same order.
- **GLM's prefill combine.** During prefill, GLM's default arithmetic contract defines a token's routed-expert sum in
  two groups that match the two ranks' expert halves: the sum over each group, then the two group sums added, then the
  shared expert. One machine computes exactly these steps; on two ranks each computes its group's sum, the ranks swap
  them, and both add them in the same order.

Nothing else is divided along its inner dimension. So a two-rank group is designed to be bit-identical to the
single-machine engine, and every exactness check of a single machine applies to it unchanged: drafted output equals
serial output, cached equals cold, chunked prefill equals whole. This is checked, not assumed: see "What is verified"
below, and the qualification page for how the checks run for each release.

## Lockstep

Rank 0 runs the server exactly as one machine does. For every call that changes model state, it:

1. gives the call the next sequence number;
2. sends it to rank 1;
3. runs it locally;
4. compares rank 1's answer (success or the error it hit, and a digest of what it computed) with its own.

Sending first lets rank 1 reach the collective operations that rank 0's own call waits on. Rank 1 runs the calls one
at a time, in arrival order, on one thread. Everything a call computes is a function of the weights and of what the
call carries. No clock, random number or environment read reaches the arithmetic.

Any disagreement ends the group: a rank that failed a call the other completed, a digest that differs, a lost
connection, or no message from the peer within the peer timeout (`--tp-peer-timeout`, 15 s by default). The requests
in flight fail, and both processes exit rather than wait. A supervisor, or you, starts the group again.

The prefix cache is the one exception. A snapshot, restore or release is a local copy on each rank with no collective
inside it. Rank 0 uses a restored prefix only when every rank reports that it restored exactly the state it saved;
otherwise every rank recomputes the prefix from scratch. A cache problem costs time, never the group.

## Boot and the identity gate

The two processes must agree before either reads a weight.

1. Rank 0 binds the rendezvous address first (`--tp-peer HOST:PORT`, the same string on both ranks).
2. Rank 1 connects to it, retrying for up to `--tp-connect-timeout` (900 s by default), and plans its memory.
3. Both send a Hello with their facts. Both compare the two Hellos with the same rule. Any fact that differs refuses
   both processes by name, with both values, before any weight is read.
4. The communicator is set up: rank 0 offers it, rank 1 checks and accepts it, then both join.
5. Each rank loads its share of the weights.
6. Rank 1 reports ready; rank 0 checks its report and starts serving. The whole boot must finish within
   `--tp-ready-timeout` (1800 s by default) after the handshake.

The facts compared include, depending on the family: the pack's identity digest, the build (commit and the executable's hash), the context
window and prefill sizes, the drafter and its settings, the expert ownership table, the transport and collective
settings, the prefix cache request, the prefill contract, and the graph settings. Rank 1 must also be able to hold at least as many slots
and cache pages as rank 0.

Before the processes start, the launcher checks each machine over SSH: the engine binaries, the model files and the
locked packages must match the release's locks on both ranks, and the driver, NCCL and CUDA library versions must be
the same on both. A difference is refused by name (for example `DRIVER_VERSION_MISMATCH_ACROSS_RANKS`).

## The transport

Two channels connect the ranks.

| Channel | Carries | Over |
| --- | --- | --- |
| Lockstep link | The call stream, answers, Hello, heartbeats | TCP to the rendezvous address and `tp_port` |
| Collectives | The sums and gathers inside each forward pass | RoCE between the two machines, or NCCL |

`REXL3_TP_TRANSPORT` chooses the collective path: `auto` (the default) uses REXL3's own RoCE exchange when every rank
can, and NCCL otherwise; `roce` and `nccl` force one. GLM-5.3 and DeepSeek-V4.1 groups use the RoCE exchange by
default; Nemotron uses NCCL. The transport setting is one of the boot facts, so both ranks always use the same one.

The RoCE exchange is a one-shot write. Each rank writes its bytes directly into a registered buffer on the other
machine, then writes a flag; the receiving kernel waits for the flag. The GB10 has no GPU-direct RDMA, but its memory is
one coherent pool shared by CPU and GPU, so a pinned host buffer is both what the network card writes and what the GPU
reads in place. Small messages take this path; NCCL takes the rest.

The two-node profiles pin `NCCL_MAX_NCHANNELS`, and the site file supplies the network interface and the HCA rails
(`NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`) for your machines.

## What is verified, and what is not

- Verified for each released two-node profile: the group's output is byte-identical to the single-machine engine on
  the release's exactness checks, at the profile's full window. The receipt of each release records these runs.
- Two ranks only. More ranks are not served by any profile.
- The HTTP API binds the leader's address. It must be protected as the security page explains.
- The source also has a request router, `rexl3-router`, that spreads requests across several servers. It is not part
  of a release bundle and is not covered by a release's qualification.

Measured speed of each two-node profile is in that release's notes, with its method.
