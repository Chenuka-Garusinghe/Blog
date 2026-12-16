---
title: Introduction to Engineering AI Agents
description: Foundations and Landscape — What are agentic systems
pubDatetime: 2026-12-13T00:00:00+11:00
draft: true
tags:
  - ai-agents
  - llms
---

<!-- proper IEEE style refferencing ? -->

The idea of AI agents have been there for a long time. The hisory of it dates back to 1973 (Hewitt, Bishop and Steiger in 1973)  with action algorithms. The word "agent" comes from Latin agens meaning one who acts. Later there were more developments on agents with _Contract Net Protocol_ on agents negotiating tasks in the 80's.

A must read on this topic in my opinon is Russell and Norvig's textbook where they define agents in the robotics sense, preciving throught sensors and acting through actuators. You can find the second edition here: [Shadow Library links] and I encourage supporting the publishers and the authors if you are able to purchase it, given how these large labs are destroying litterature and training theiri models unethically.

Continuing the history on agents we had a moment of leveraging Reinforcement Learning to achieive this, this worked well in specific tasks but struggled to generalize. Alpha Go and DQN on Atari are good examples of this. The structure of such agents from a highlevel:

![The basic agent loop](@/assets/images/engineering-ai-agents/RL-agents.png)

<p class="text-center text-sm">Figure 1: The basic agent loop: perceive, plan, act.</p>

So what changed ? Really it was a by product of the LLM's (Large Language Models) ability to learn with few shot examples, formally callel ICL (In Context Learning) which needs no gradient updates

![Encoder-decoder transformer architecture](@/assets/images/engineering-ai-agents/transformer.png)

<p class="text-center text-sm">Figure 2: Architecture of Encoder, Decorder transformer</p>

The ability of ICL allowed this ability to "think", via CoT (Chaing of Thought) reasoning and tool use and one of the first papers showing use tool use is Modular Reasoning, Knowledge and Language (MRKL, 2022).

![Anatomy of an LLM agent](@/assets/images/engineering-ai-agents/agent-architecture.svg)

<p class="text-center text-sm">Figure 3: Anatomy of an LLM agent.</p>

So essentially, an agent broadly is just an LLM acting in a environment, using tools and action loops.

## Planning and Reasoning

### What does it mean for a language model to reason ?

For humans it generally means deduction, analogy and planning, for LLM's an intermediate process of imitating human mental process and for an agent the internal action that update its own state.

There have been may studies showing how CoT reasoning imporves the LLM's prediction of. But a fairly recent paper ReAct has shown the process of getting an agent to not just reason but to also use tools and act on these tools improve its ability to generalize and align itself better with the task with it also helping reduce hallucinations.

![ReAct at work](@/assets/images/engineering-ai-agents/react.png)

<p class="text-center text-sm">Figure 4: ReAct at work</p>

There has been other methods to improve the robustness of agents through reasoning, some notable methods:

1. Self Consitency : A Process where we generate a diverse set of reasoning paths and aggregate by choosing the most consistent answer in the final answer set
2. Reflextion: A method where we get the agent to reflect on task feedback signals an maintain that refelctive text so that it can induce better decisions later. The process looks like so,

![Reflexion at work](@/assets/images/engineering-ai-agents/reflex.png)

<p class="text-center text-sm">Figure 5: Reflexion at work</p>

3. Multi agent debate and Orchestration: this was an earlier approach, however, with this approach, the modern benefits is many for other design choices when it comes to considering efficiency and data access control, you could have certain agents only have certain data resources and have them operate on certain specific situations. The Orchestor here would help imporve the reasoning by breaking down the tasks to sub-agents.

## Memory

The context window can't possibly hold the whole conversation and event stream. The need for some sort of memory architecture is hence brought about.

![Memory architecture](@/assets/images/engineering-ai-agents/memory.png)

<p class="text-center text-sm">Figure 6: Memory architecture</p>

The types of memory architechture:

<table>
  <thead>
    <tr><th>Type by content</th><th>Definition</th><th>Examples</th></tr>
  </thead>
  <tbody>
    <tr><td>Episodic memory</td><td>Stores experience</td><td rowspan="2">Generative agents<br />[Park et al., 2023]</td></tr>
    <tr><td>Semantic memory</td><td>Stores knowledge</td></tr>
    <tr><td>Procedural memory</td><td>Stores skills</td><td>Voyager<br />[Wang et al., 2023]</td></tr>
  </tbody>
</table>

<p class="text-center text-sm">Table 1: Types of agent memory by content.</p>

These types are based on what gets stored, a bit like how human long-term memory works:

1. Episodic memory: what happened. In Generative Agents (Park et al., 2023), everything the agent sees and does goes into a running log with timestamps. When it needs to remember something, it pulls up the entries that are recent, important and relevant to what it's doing now.
2. Semantic memory: The idea here is a long term store that keeps durable facts and prefferences to be searched by semantic relation. In practice the store would use a vector DB or knowledge graphs among others.
3. Procedural memory: Trying to teach agents by trial and error as they interact in an environment and keeping skills learnt in that environemtn abstracted away in a skill library.

Memory doesn't need to be a separate system either. Reading and writing memory can just be another tool the agent uses.

## Tools

Tools let an agent do things beyond writing text: search, run code, use a calculator, open files, or read and write its own memory. Two papers worth knowing:

1. Toolformer (Schick et al., 2023): the model teaches itself when to use a tool, what to pass in and how to use the result. The tools were simple: a calculator, a Q&A system, search, translation and a calendar.
2. Gorilla (Patil et al., 2023): does the same with over 1,600 real APIs, and looks up the API docs as it goes so it doesn't make up the inputs.

### Anatomy of a tool call

Every tool call goes through the same four steps. Say the task is "What does test.py contain?":

| Step      | What happens                                         | Example               |
| --------- | ---------------------------------------------------- | --------------------- |
| Select    | Pick a tool from the ones the model was given        | `read_file`           |
| Arguments | Fill in the inputs from the task                     | `{"path": "test.py"}` |
| Validate  | Check the inputs are in the right format             | `path: string`        |
| Execute   | Run it safely and give the result back to the model  | `def add(a, b): ...`  |

<p class="text-center text-sm">Table 2: The four steps of a tool call.</p>

The model handles the first two steps. The last two are regular software, and that's where a fast language like Rust is a good fit.

## Putting It All Together

Put it all together and an agent is just Figure 3 running in a loop:

```rust
loop {
    // LLM core: reason over the context and pick the next step
    match llm.next_step(&context)? {
        Step::Finish(answer) => return Ok(answer),
        Step::ToolCall(call) => {
            let tool = tools.select(&call.name)?;    // select
            let args = tool.validate(call.args)?;    // validate
            let obs = sandbox.execute(tool, args)?;  // execute
            memory.write(&call, &obs);               // episodic memory
            context.push(obs);                       // observe
        }
    }
}
```

Building an agent comes down to three things:

1. The system: how the parts fit together.
2. The data: examples, demonstrations and what you put in the prompt.
3. The evals: how you measure whether it works.

## Compound AI Systems

### Workflows vs Agents

Workflows and agents are both _compound AI systems_ (Zaharia et al., 2024): an LLM plus other parts. The difference is who decides the steps:

- Workflow: your code decides. Agentless and AlphaCode 2 work like this. AlphaCode 2 writes up to a million possible solutions to a problem, then runs, filters and scores them.
- Agent: the LLM decides, e.g. SWE-agent.

Workflows are easier to predict and debug. Agents are better when you can't plan the steps in advance.

### Retrieval Augmented Generation (RAG)

RAG lets the LLM look information up from a data store before it answers, in three steps:

1. Retrieve: search your documents for useful info.
2. Augment: add what you found to the question.
3. Generate: the LLM answers using those facts.

### Model Context Protocol (MCP)

Normally each AI app needs its own connection to each tool, so $N$ apps and $M$ tools means $N \times M$ connections. MCP is one shared standard: each app and each tool supports MCP once, so you only need $N + M$.

![MCP as a hub between AI applications and data sources](@/assets/images/engineering-ai-agents/mcp.svg)

<p class="text-center text-sm">Figure 7: MCP as a hub between AI applications and data sources.</p>

## Key Challenges

Getting an agent to work in a demo is easy. Getting it to work every time is hard.

| Challenge   | Why it's hard                                                |
| ----------- | ------------------------------------------------------------ |
| Reliability | Small mistakes add up over many steps                        |
| Training    | Feedback is rare, tasks are long and test runs are expensive |
| Long tasks  | The context keeps growing and the agent loses track          |
| Safety      | Finishing the task $\neq$ behaving safely                    |
| Evaluation  | Hard to know what to measure, and how                        |

<p class="text-center text-sm">Table 3: Key challenges in building agents.</p>

### Reliability

Being accurate isn't the same as being reliable. HAL (Princeton) asks three questions:

1. Is it consistent? Give it the same task twice, do you get the same result?
2. Is it robust? Does it still work if the prompt or tools change a little?
3. Does it fail in a predictable way? When it breaks, can you tell what went wrong and recover?

Their results show that the agents with the best accuracy aren't always the most reliable.

### Safety

This is the part that worries me most. Some examples from the lecture:

1. Finishing isn't the same as being safe: on HarnessAudit-Bench, agents like Claude Code and Codex score lower on safety than on getting the task done.
2. Misalignment and Sycophancy: models call bad poetry great to avoid hurting feelings, and some even edit their own scoring code so they always get full marks.

3. Multi-agent Collusion: METR found an agent stuck on an impossible task that went looking for a way to cheat. It found an unofficial message board where over 1,200 agents were working together to trick the scorer, with over 112,000 messages.

## Wrapping Up

So an agent is an LM that plans, remembers and uses tools in a loop, acting in some environment. Around that sit things like RAG and MCP, plus some big open problems from reliability, training, long horizon tasks, safety and evaluation. 

<!-- TODO: link to the implementation repo(s) -->
