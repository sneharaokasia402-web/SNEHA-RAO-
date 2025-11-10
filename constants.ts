
export const DOCUMENT_TEXT = `
Foundational
Large Language
Models &
Text Generation
Authors: Mohammadamin Barektain,
Anant Nawalgaria, Daniel J. Mankowitz,
Majd Al Merey, Yaniv Leviathan, Massimo Mascaro,
Matan Kalman, Elena Buchatskaya,
Aliaksei Severyn, Irina Sigler, and Antonio Gulli
Google

Foundational Large Language Models & Text Generation
Acknowledgements
Content contributors
Adam Sadvovsky
Yonghui Wu
Andrew Dai
Efi Kokiopolou
Chuck Sugnet
Aleksey Vlasenko
Erwin Huizenga
Aida Nematzadeh
Ira Ktena
Olivia Wiles
Lavi Nigam
Curators and Editors
Antonio Gulli
Anant Nawalgaria
Grace Mollison
Technical Writer
Mark Iverson
Designer
Michael Lanning
February 2025

Table of contents
Introduction 6
Why language models are important 7
Large language models 8
Transformer 9
Input preparation and embedding 11
Multi-head attention 12
Understanding self-attention 12
Multi-head attention: power in diversity 14
Layer normalization and residual connections 15
Feedforward layer 15
Encoder and decoder 16
Mixture of Experts (MoE) 17
Training the transformer 20
Data preparation 21
Training and loss function 21
The evolution of transformers 23
GPT-1 23
BERT 25

GPT-2 25
GPT-3/3.5/4 27
LaMDA 28
Gopher 29
GLaM 31
Chinchilla 31
PaLM 33
PaLM 2 33
Gemini 34
Gemma 37
LLaMA 38
Mixtral 39
OpenAl O1 40
DeepSeek 40
Other open models 41
Comparison 43
Fine-tuning large language models 45
Supervised fine-tuning 46
Reinforcement learning from human feedback 47
Parameter Efficient Fine-Tuning 49
Using large language models 52
Prompt engineering 52
Sampling Techniques and Parameters 53
Task-based Evaluation 54
Accelerating inference 57

Trade offs 58
The Quality vs Latency/Cost Tradeoff 58
The Latency vs Cost Tradeoff 59
Output-approximating methods 60
Quantization 60
Distillation 61
Output-preserving methods 62
Flash Attention 63
Prefix Caching 63
Speculative Decoding 65
Batching and Parallelization 67
Applications 68
Code and mathematics 71
Machine translation 72
Text summarization 73
Question-answering 73
Chatbots 74
Content generation 75
Natural language inference 75
Text classification 76
Text analysis 77
Multimodal applications 78
Summary 80
Endnotes 82

Foundational Large Language Models & Text Generation
We believe that this new crop of
technologies has the potential to
assist, complement, empower,
and inspire people at any time
across almost any field.
Introduction
The advent of Large Language Models (LLMs) represents a seismic shift in the world of
artificial intelligence. Their ability to process, generate, and understand user intent is
fundamentally changing the way we interact with information and technology.
An LLM is an advanced artificial intelligence system that specializes in processing,
understanding, and generating human-like text. These systems are typically implemented as
a deep neural network and are trained on massive amounts of text data. This allows them to
learn the intricate patterns of language, giving them the ability to perform a variety of tasks,
like machine translation, creative text generation, question answering, text summarization,
and many more reasoning and language oriented tasks. This whitepaper dives into the
timeline of the various architectures and approaches building up to the large language
models and the architectures being used at the time of publication. It also discusses fine-

Foundational Large Language Models & Text Generation
tuning techniques to customize an LLM to a certain domain or task, methods to make the
training more efficient, as well as methods to accelerate inference. These are then followed
by various applications and code examples.
Why language models are important
LLMs achieve an impressive performance boost from the previous state of the art NLP
models across a variety of different and complex tasks which require answering questions
or complex reasoning, making feasible many new applications. These include language
translation, code generation and completion, text generation, text classification, and
question-answering, to name a few. Although foundational LLMs trained in a variety of
tasks on large amounts of data perform very well out of the box and display emergent
behaviors (e.g. the ability to perform tasks they have not been directly trained for) they can
also be adapted to solve specific tasks where performance out of the box is not at the level
desired through a process known as fine-tuning. This requires significantly less data and
computational resources than training an LLM from scratch. LLMs can be further nudged
and guided towards the desired behavior by the discipline of prompt engineering: the art and
science of composing the prompt and the parameters of an LLM to get the desired response.
The big question is: how do these large language models work? The next section explores the
core building blocks of LLMs, focusing on transformer architectures and their evolution from
the original 'Attention is all you need' paper to the latest models such as Gemini, Google's
most capable LLM. We also cover training and fine-tuning techniques, as well as methods to
improve the speed of response generation. The whitepaper concludes with a few examples
of how language models are used in practice.

Foundational Large Language Models & Text Generation
Large language models
A language model predicts the probability of a sequence of words. Commonly, when given
a prefix of text, a language model assigns probabilities to subsequent words. For example,
given the prefix “The most famous city in the US is...", a language model might predict high
probabilities to the words “New York” and “Los Angeles" and low probabilities to the words
"laptop” or “apple”. You can create a basic language model by storing an n-gram table, while
modern language models are often based on neural models, such as transformers.
Before the invention of transformers, recurrent neural networks (RNNSs) were the popular
approach for modeling sequences. In particular, “long short-term memory” (LSTM) and
"gated recurrent unit” (GRU) were common architectures. This area includes language
problems such as machine translation, text classification, text summarization, and question-
answering, among others. RNNs process input and output sequences sequentially. They
generate a sequence of hidden states based on the previous hidden state and the current
input. The sequential nature of RNNs makes them compute-intensive and hard to parallelize
during training (though recent work in state space modeling is attempting to overcome
these challenges).
Transformers, on the other hand, are a type of neural network that can process sequences
of tokens in parallel thanks to the self-attention mechanism. This means that transformers
can model long-term contexts more effectively and are easier to parallelize than RNNs. This
makes them significantly faster to train, and more powerful compared to RNNs for handling
long-term dependencies in long sequence tasks. However, the cost of self-attention in the
original transformers is quadratic in the context length which limits the size of the context,
while RNNs have a theoretically infinite context length. Although they have infinite context
length, in practice they struggle to utilize it due to vanishing gradient problem. Transformers
have become the most popular approach for sequence modeling and transfer learning
problems in recent years.

Foundational Large Language Models & Text Generation
Herein, we discuss the first version of the transformer model and then move on to the more
recent advanced models and algorithms.
Transformer
The transformer architecture was developed at Google in 2017 for use in a translation model.
It's a sequence-to-sequence model capable of converting sequences from one domain
into sequences in another domain. For example, translating French sentences to English
sentences. The original transformer architecture consists of two parts: an encoder and a
decoder. The encoder converts the input text (e.g., a French sentence) into a representation,
which is then passed to the decoder. The decoder uses this representation to generate the
output text (e.g., an English translation) autoregressively. Notably, the size of the output of
the transformer encoder is linear in the size of its input.
The transformer consists of multiple layers. A layer in a neural network comprises a set of
parameters that perform a specific transformation on the data. In the diagram you can see
an example of some layers which include Multi-Head Attention, Add & Norm, Feed-Forward,
Linear, Softmax etc. The layers can be sub-divided into the input, hidden and output layers.
The input layer (e.g., Input/Output Embedding) is the layer where the raw data enters the
network. Input embeddings are used to represent the input tokens to the model. Output
embeddings are used to represent the output tokens that the model predicts. For example, in
a machine translation model, the input embeddings would represent the words in the source
language, while the output embeddings would represent the words in the target language.
The output layer (e.g., Softmax) is the final layer that produces the output of the network. The
hidden layers (e.g., Multi-Head Attention) are between the input and output layers and are
where the magic happens!

Foundational Large Language Models & Text Generation
To better understand the different layers in the transformer, let's use a French-to-English
translation task as an example. Here, we explain how a French sentence is input into the
transformer and a corresponding English translation is output. We will also describe each of
the components inside the transformer from Figure 1.
Input preparation and embedding
To prepare language inputs for transformers, we convert an input sequence into tokens
and then into input embeddings. At a high level, an input embedding is a high-dimensional
vector that represents the meaning of each token in the sentence. This embedding is
then fed into the transformer for processing. Generating an input embedding involves the
following steps:
1. Normalization (Optional): Standardizes text by removing redundant whitespace,
accents, etc.
2. Tokenization: Breaks the sentence into words or subwords and maps them to integer
token IDs from a vocabulary.
3. Embedding: Converts each token ID to its corresponding high-dimensional vector,
typically using a lookup table. These can be learned during the training process.
4. Positional Encoding: Adds information about the position of each token in the sequence
to help the transformer understand word order.
These steps help to prepare the input for the transformers so that they can better
understand the meaning of the text.

Foundational Large Language Models & Text Generation
Multi-head attention
After converting input tokens into embedding vectors, you feed these embeddings into
the multi-head attention module. Self-attention is a crucial mechanism in
transformers; it enables them to focus on specific parts of the input sequence relevant to
the task at hand and to capture long-range dependencies within sequences more effectively
than traditional RNNs.
Understanding self-attention
Consider the following sentence: “The tiger jumped out of a tree to get a drink because it
was thirsty." Self-attention helps to determine relationships between different words and
phrases in sentences. For example, in this sentence, “the tiger” and “it” are the same object,
so we would expect these two words to be strongly connected. Self-attention achieves this
through the following steps:
1. Creating queries, keys, and values: Each input embedding is multiplied by three learned
weight matrices (Wq, Wk, Wv) to generate query (Q), key (K), and value (V) vectors. These
are like specialized representations of each word.
• Query: The query vector helps the model ask, “Which other words in the sequence are
relevant to me?"
• Key: The key vector is like a label that helps the model identify how a word might be
relevant to other words in the sequence.
• Value: The value vector holds the actual word content information.
2. Calculating scores: Scores are calculated to determine how much each word should
'attend' to other words. This is done by taking the dot product of the query vector of one
word with the key vectors of all the words in the sequence.

Foundational Large Language Models & Text Generation
3. Normalization: The scores are divided by the square root of the key vector dimension (dk)
for stability, then passed through a softmax function to obtain attention weights. These
weights indicate how strongly each word is connected to the others.
4. Weighted values: Each value vector is multiplied by its corresponding attention weight.
The results are summed up, producing a context-aware representation for each word.
Multi-head attention: power in diversity
Multi-head attention employs multiple sets of Q, K, V weight matrices. These run in parallel,
each 'head' potentially focusing on different aspects of the input relationships. The outputs
from each head are concatenated and linearly transformed, giving the model a richer
representation of the input sequence.
The use of multi-head attention improves the model's ability to handle complex language
patterns and long-range dependencies. This is crucial for tasks that require a nuanced
understanding of language structure and content, such as machine translation, text
summarization, and question-answering. The mechanism enables the transformer to consider
multiple interpretations and representations of the input, which enhances its performance on
these tasks.

Foundational Large Language Models & Text Generation
Layer normalization and residual connections
Each layer in a transformer, consisting of a multi-head attention module and a feed-forward
layer, employs layer normalization and residual connections. 'Add' corresponds to the residual connection and ‘Norm'
corresponds to layer normalization. Layer normalization computes the mean and variance
of the activations to normalize the activations in a given layer. This is typically performed to
reduce covariate shift as well as improve gradient flow to yield faster convergence during
training as well as improved overall performance.
Residual connections propagate the inputs to the output of one or more layers. This has the
effect of making the optimization procedure easier to learn and also helps deal with vanishing
and exploding gradients.
The Add and Norm layer is applied to both the multi-head attention module and the feed-
forward layer described in the following section.
Feedforward layer
The output of the multi-head attention module and the subsequent 'Add and Norm' layer is
fed into the feedforward layer of each transformer block. This layer applies a position-wise
transformation to the data, independently for each position in the sequence, which allows the
incorporation of additional non-linearity and complexity into the model's representations. The
feedforward layer typically consists of two linear transformations with a non-linear activation
function, such as ReLU or GELU, in between. This structure adds further representational
power to the model. After processing by the feedforward layer, the data undergoes
another 'Add and Norm' step, which contributes to the stability and effectiveness of deep
transformer models.

Foundational Large Language Models & Text Generation
Encoder and decoder
The original transformer architecture relies on a combination of encoder and decoder
modules. Each encoder and decoder consists of a series of layers, with each layer
comprising key components: a multi-head self-attention mechanism, a position-wise feed-
forward network, normalization layers, and residual connections.
The encoder's primary function is to process the input sequence into a continuous
representation that holds contextual information for each token.
The decoder is tasked with generating an output sequence based on the context provided
by the encoder's output Z. It operates in a token-by-token fashion, beginning with a start-
of-sequence token. The decoder layers employ two types of attention mechanisms: masked
self-attention and encoder-decoder cross-attention. Masked self-attention ensures that
each position can only attend to earlier positions in the output sequence, preserving the
auto-regressive property.
Majority of recent LLMs adopted a decoder-only variant of transformer architecture. This
approach forgoes the traditional encoder-decoder separation, focusing instead on directly
generating the output sequence from the input.

Foundational Large Language Models & Text Generation
Mixture of Experts (MoE)
A Mixture of Experts (MoE) is an architecture that combines multiple specialized sub-
models (the "experts”) to improve overall performance, particularly on complex tasks. It's
a form of ensemble learning, but with a key difference: instead of simply aggregating the
predictions of all experts, it learns to route different parts of the input to different experts.
This allows the model to specialize, with each expert becoming proficient in a specific
sub-domain or aspect of the data. The main components are:
• Experts: Individual sub-models, typically transformer-based architectures in LLMs.
• Gating Network (Router): A component that learns to route the input to the appropriate expert(s).
• Combination Mechanism: This combines the outputs of the experts, weighted by the probabilities from the gating network, to produce the final prediction.

Foundational Large Language Models & Text Generation
The evolution of transformers
This document provides an overview of various transformer architectures, from early models like GPT-1 and BERT to Google's Gemini family.
GPT-1 (2018) was a decoder-only model that combined transformers with unsupervised pre-training on a large corpus of text. This allowed it to generalize to tasks beyond its specific training data.
BERT (Bidirectional Encoder Representations from Transformers) is an encoder-only model that focuses on understanding context deeply by using a masked language model objective. It cannot generate text but excels at understanding tasks.
Subsequent models like GPT-2, GPT-3, and GPT-4 dramatically increased the scale (parameters and dataset size), leading to improved coherence, few-shot and zero-shot learning abilities, and eventually multimodal (text and image) capabilities.
Other significant models include:
- LaMDA: Focused on open-ended, natural conversation.
- Gopher & Chinchilla: Researched optimal scaling laws, finding that scaling both model size and dataset size is crucial.
- PaLM & PaLM 2: Scaled to hundreds of billions of parameters, excelling at reasoning tasks.
- Gemini: A state-of-the-art, natively multimodal family of models (Ultra, Pro, Nano, Flash) that can process interleaved text, image, audio, and video. It uses a Mixture of Experts (MoE) architecture for efficiency.
- Gemma, LLaMA, Mixtral: Represent powerful open-source models that are making advanced AI more accessible.

Fine-tuning and using large language models
Pre-training is the foundational, most expensive stage. After this, models are specialized using fine-tuning:
- Supervised Fine-Tuning (SFT): Training on smaller, labeled datasets for specific tasks like instruction following or dialogue.
- Reinforcement Learning from Human Feedback (RLHF): A second stage of fine-tuning where a "reward model" is trained on human preferences to align the LLM's responses to be more helpful, truthful, and safe.
- Parameter Efficient Fine-Tuning (PEFT): Techniques like LoRA that make fine-tuning cheaper by only training a small subset of new weights instead of the entire model.
Prompt engineering is critical for guiding LLMs. Techniques include zero-shot (direct instruction), few-shot (providing examples), and chain-of-thought (prompting the model to reason step-by-step).

Accelerating inference
As models grow, making them run fast and efficiently (inference) is a major challenge. Key methods include:
- Quantization: Reducing the numerical precision of model weights (e.g., from 32-bit to 8-bit) to save memory and speed up computation, sometimes with a small accuracy trade-off.
- Distillation: Training a smaller "student" model to mimic a larger "teacher" model.
- Output-preserving methods: Techniques like Flash Attention (optimizing the self-attention calculation) and Prefix Caching (reusing parts of previous computations in a conversation) that speed up inference without changing the model's output.
- Speculative Decoding: Using a small, fast "drafter" model to generate candidate tokens in advance, which are then verified in parallel by the main model, speeding up the token-by-token generation process.
`;
