<div align="center">
<h1 style="padding: 0 0 16px 0">LMSway&nbsp;<img src="client/public/logo-full-res.png" alt="LMSway logo" height="36" align="absmiddle"></h1>
<h3 style="font-size: 22px">Concept Injection Platform</h3>
</div>

### Activation Steering and Concept Injection
Large Language Models: you know them, you (maybe) love them. But do they love you? Do LLMs have emotions?... **No**. At least not the way humans and monkeys and dogs and (debatably) cats have emotions. LLMs _do_ have a subconcious though. Again, not like any subconcious we know of in living organisms, but a subconcious nonetheless. A chatbot's digital "subconcious" is a construct of the activations of its internal layers, or states. For every forward pass that generates a token, an LLM's internal states form a highly abstract, quantified concept, representing a real, human idea. Essentially, an AI's internal states come together to form concepts, which get ever more refined as their associated vectors go up from one layer to the next, until they are output as natural language.

The conventional way of manipulating LLM thought is through **prompt engineering**: using in-context, natural language descriptions of style or content to shape internal concepts and, ultimately, output. And that works. It works great, even. Telling an LLM what to do directly through its input stream is the underpinning of most agentic systems today, and it's how most useful outputs are generated.

Depending on the context, however, you may find prompt engineering insufficient. If you require a long system/agent prompt in an already context-heavy stream, then not only is that prompt engineering bogging down space that could otherwise be used for important data that could _only_ be represented soundly in model context, but you also run the risk of having your system prompt neglected by poorly focused attention. Or, worse still, in-context instructions/guidrails run the risk of being overwritten, leading to model hijacking. Definitely not ideal.

Let me introduce you to: **Concept Injection**\
Q: What is it?\
A: It's a specific application of **activation steering**\
Q: And what is that?

Recall: "[...] an LLM's internal states form a highly abstract, quantified concept, representing a real, human idea." What if, instead of trying to modify the concepts inside a model by feeding tailored inputs, we modify the concepts as they are in the model? We can use activation steering to achieve that. I will explain exactly how this works (specifically in this platform), but if you would like a foundational source on this, go [here](https://arxiv.org/pdf/2308.10248).

### Breakdown

Say we have a long response to the prompt, "Write a story." That response may contain the substring, "the red elephant." With activation steering, and more specifically concept injection, we can take the "essence" of "the red elephant" and amplify that essence internally.

* The selected phrase is tokenized in context. The model runs over the chat-template prompt and the response together, and the selection covers the response tokens whose characters overlap it, so those tokens keep the context they were generated in. For `" the red elephant"` in a response, the tokens are [`" the"`,`" red"`,`" elephant"`], each with its leading space (the IDs depend on the model).
* Each ID indexes a row of the embedding matrix, giving $x_t \in \mathbb{R}^d$. Position information is added here, or applied inside attention (RoPE)
* At a steering layer $L$, the residual stream `l_out-L` is read for every token: $h_t \in \mathbb{R}^d$. $L$ defaults to half the model's layers. `STEER_LAYER` changes it for the server, and each client can pick its own. The states are read with any steering vector taken out, so they are always the unsteered ones.
* The selected tokens are averaged: $\mu_{\text{sel}} = \frac{1}{\lvert S \rvert}\sum_{t \in S} h_t$, where $S$ is the set of highlighted tokens.
* The reference is subtracted. $\mu_{\text{ref}}$ is the mean activation at the same layer over neutral reply passages in four registers (expository, instructional, narrative and conversational). Each passage is decoded as the response to its prompt, and the per-passage means are averaged. It is cached per layer. The direction is $v = \mu_{\text{sel}} - \mu_{\text{ref}}$, which keeps what sets the highlight apart from ordinary text: its style and its content both.
* The direction is normalized: $\hat{u} = v / \lVert v \rVert$.
* It is scaled: the steering vector is $\alpha \cdot s \cdot \hat{u}$. Here $s$ is the length at $\alpha = 1$, calibrated once at load (`calibration.py`). For each of five style pairs, it finds the vector length that multiplies the perplexity of neutral text by $e^2$ at $\alpha = 5$, the top of the client's slider, and takes the median across pairs. Other steering layers get $s$ scaled by the ratio of their median residual norm to the default layer's. The client's $\alpha$ runs from $-5$ to $5$ (the server accepts $\pm 10$), and a negative $\alpha$ steers away from the highlight.
* It is injected: the vector is added to the output of layer $L$ at every position decoded while it is set, the prompt included. Setting or changing it re-decodes the context from the first position decoded under the old vector, so the memory always matches what the current vector would have produced from the start. Words generated ahead of the client under the old steering are dropped. The later layers then work from the shifted state, and the logits, and so the next sampled word, come from there.

_Longer README coming soon_

_a shockerguy production_