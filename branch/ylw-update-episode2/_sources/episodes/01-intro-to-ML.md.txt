# Introduction to Machine Learning


Nowadays, you might hear people talking about buzzwords such as Artificial Intelligence (AI), Deep Learning (DL), and Machine Learning (ML), etc. But what do these terms actually mean? Are they describing the same thing, or are there differences between them? How are they connected, and what is the relationship between them?


In this episode, we will explore what machine learning is and why it has become so popular in recent years. We will clarify the relationships between AI, ML, and DL, and discuss how ML fits into the broader picture of AI. We will also take a look at the history of AI, including its three major waves of growth and two AI winters, before concluding with representative applications of machine learning across different domains.


:::{objectives}
- Provide a general overview of machine learning.
- Explain the relationship between artificial intelligence, machine learning, and deep learning.
- Introduce the history of AI, highlighting its major booms and AI winters.
- Explore representative real-world applications of machine learning across different domains.
:::


:::{instructor-note}
- 15 min teaching
- 0 min exercising
:::


## What is Machine Learning?


ML is a field of computer science that studies algorithms and techniques enabling computers to learn patterns from data and make predictions or decisions **without being explicitly programmed**. It automates solutions to complex problems that are difficult to solve using conventional programming methods.
- In **conventional programming**, the programmer explicitly codes the logic (rules) to transform inputs (data) into outputs (answers), making it suitable for well-defined, rule-based tasks.
- In **machine learning**, the system learns the logic (rules) from data and answers, making it ideal for complex, pattern-based tasks where explicit rules are hard to define. - The choice between them depends on the problem, data availability, and complexity.


:::{figure} ../images/fundamentals/classic-programming-vs-ML.jpg
:align: center
:width: 90%

*Figure: Classic programming vs. machine learning. [Source](https://twimlai.com/resources/kubernetes-for-mlops/)*.
:::


## Why Does Machine Learning Matter?


Why should we use ML, and why should we care about AI? In today's world, we generate **enormous amounts of data** through scientific experiments, industrial processes, digital services, and everyday activities.
However, collecting data is only the first step; the real value lies in our ability to **extract useful information and knowledge from data**.


Traditional programming approaches rely on explicitly defined rules and instructions, which can be difficult to develop when dealing with complex problems or large and diverse datasets.
Machine learning offers a different approach: **instead of programming every rule, we allow computers to learn patterns and relationships from data, enabling them to make predictions, identify trends, and support decision-making**.
This makes ML a powerful tool for solving problems that would otherwise be difficult, time-consuming, or even impossible to address using conventional approaches.


More broadly, AI is changing the way we conduct research, develop technologies, and interact with the world.
It is creating new opportunities across many domains, from accelerating scientific discovery and improving healthcare to optimizing industrial processes and enabling more intelligent services.
At the same time, AI is not a magic solution to every problem.
Its results depend on the quality of data, the methods being used, and how carefully the systems are designed and evaluated.
Understanding AI and ML is therefore important not only for those who develop these technologies but also for those who use them.
By understanding their capabilities, limitations, and potential risks, we can make better decisions about when and how to use them effectively and responsibly.


## Relation with Artificial Intelligence and Deep Learning


:::{figure} ../images/fundamentals/relationship-AI-ML-DL.png
:align: center
:width: 60%

*Figure: The relationship between artificial intelligence, machine learning, and deep learning. [Source](https://carpentries-lab.github.io/deep-learning-intro/).*
:::


AI is the broadest field, encompassing any technique that enables computers to mimic human intelligence, such as reasoning, problem-solving, perception, and decision-making.
AI includes a wide range of approaches, from rule-based systems (like expert systems) to modern data-driven methods. It aims to create systems that can perform tasks that typically require human intelligence, such as playing chess, recognizing images, or understanding language.


ML is a subset of AI that focuses on algorithms and models that learn patterns from data to make predictions or decisions **without being explicitly programmed**.
ML is one of the primary ways to achieve AI. It enables systems to improve performance over time by learning from experience (data) rather than relying solely on hardcoded rules. ML includes various techniques like supervised learning (*e.g.*, regression, classification), unsupervised learning (*e.g.*, clustering, dimensionality reduction), and reinforcement learning.


DL is a specialized subset of ML, and it leverages artificial neural networks inspired by the human brain to tackle tasks like image recognition, speech processing, and natural language understanding. DL excels in handling unstructured data (*e.g.*, images, audio, text) and requires significant computational power and large datasets for training.


## Machine Learning in a Bigger Picture


### AI through the decades: Booms and winters


The history of AI is often described as a sequence of **three major booms**, separated by two periods known as **AI winters**. These periods reflect how expectations, technological capabilities, research progress, and available funding have evolved over time.
Looking at this history helps us understand that today's AI revolution did not happen overnight; it is the result of decades of research, successes, failures, and technological breakthroughs.


:::{figure} ../images/fundamentals/three-booms-two-winters-of-ai.jpg
:align: center
:width: 95%
:::


| Period | Main reasons / drivers | Key achievements |
| :----: | :--------------------: | :--------------: |
| Beginning of AI <br> (1940s–1950s) | Early interest in whether machines could <br> simulate human intelligence | Artificial neuron model (1943), <br> Turing Test (1950), <br> Dartmouth Conference (1956), <br> Perceptron (1957) |
| First AI boom <br> (1950s–1970s) | Optimism about symbolic reasoning, <br>problem-solving, and <br>government research funding | Logic Theorist, <br> General Problem Solver, <br> search algorithms, <br> early NLP |
| First AI winter <br> (1970s–early 1980s) | Limited computing power, unrealistic <br> expectations, and difficulties handling <br> real-world complexity | Reduced funding and <br> research interest |
| Second AI boom <br> (~1980s) | Growing commercial interest and <br> demand for knowledge-based systems | Expert systems, backpropagation, <br> multilayer neural networks, <br> Hopfield networks |
| Second AI winter <br> (late 1980s–1990s) | Expert systems were expensive, <br> difficult to maintain, and hard to scale | Reduced investment, <br> while statistical ML and <br> probabilistic methods <br> continued developing |
| Third AI boom <br> (2010s–present) | Big data, powerful GPUs,<br>improved algorithms, <br>increased computing resources | AlexNet (2012), CNNs, <br>Transformers (2017), LLMs, <br> generative AI, and multimodal AI |


### Is another AI winter coming? Are we in an AI bubble?


Given the history of AI, with three major waves of enthusiasm and two AI winters, an important question arises: are we heading toward another AI bubble, or even a third AI winter? Today, AI is attracting enormous investment, and expectations around generative AI, large language models, and autonomous AI agents are growing rapidly. However, despite impressive achievements, challenges remain, including high computational costs, energy consumption, data limitations, reliability issues, and uncertainty about the long-term economic returns of AI investments. Some people believe that expectations are growing faster than the technology's actual capabilities and practical value, raising concerns about a potential AI bubble.


On the other hand, today's AI landscape is fundamentally different from previous AI booms. AI technologies are already being widely adopted in scientific research, industry, healthcare, education, and everyday applications. Rather than simply asking whether another AI winter is coming, we should consider how AI will evolve, which applications will deliver sustainable value, and what limitations still need to be overcome. Whether we are experiencing an AI bubble or the beginning of a lasting technological transformation remains an open question. One lesson from history is clear: technological progress does not always follow the expectations or hype surrounding it.


:::{callout} Take-home messages: A brief history of AI
:class: dropdown

- **AI is not new**: The field has been around since the 1950s, with decades of research behind today's breakthroughs.
- **Progress comes in waves**: AI development has experienced three major booms and two AI winters, reflecting changing expectations, capabilities, and investment.
- **No single breakthrough made AI possible**: Progress has relied on advances in algorithms, computing power, data availability, and hardware.
- **Different approaches have shaped AI**: From symbolic reasoning and expert systems to statistical machine learning, deep learning, and generative AI.
- **Today's AI boom is built on the past**: Modern technologies such as LLMs and multimodal models are the result of decades of accumulated research and technological advances.
- **Hype and reality are not always the same**: AI has enormous potential, but understanding its limitations and focusing on real-world value is essential.
:::


## Machine Learning Applications


### Problems can be solve with ML


ML is used across a wide range of industries and real-world problems in healthcare, finance, computer vision (CV), natural language processing (NLP), manufacturing industry, and cybersecurity.
Below are key categories of problems that can be applied using ML/DL.


| Application area | Example use Cases |
| :--------------: | :---------------: |
| Healthcare | Disease prediction and diagnosis, medical image <br> analysis, drug discovery |
| Finance | Fraud detection, credit scoring, algorithmic trading
| Retail & e-commerce | Product recommendations, customer segmentation, <br>demand forecasting |
| Transportation & autonomous systems | Self-driving cars, traffic prediction, route optimization |
| Natural language processing | Chatbots and virtual assistants, sentiment analysis, <br>language translation |
| Manufacturing & industry | Predictive maintenance, quality control, <br>supply chain optimization |
| Computer vision | Facial recognition, object detection, image classification |


### Problems can't be solve with ML


ML is powerful, but it’s not magic. It’s a tool for finding patterns in data but has no idea what the patterns mean. Therefore it is not a substitute for human reasoning, creativity, or ethical judgment.


Below are key categories of problems that cannot be solved with ML due to inherent limitations, regardless of data or computational advancements.
- **Problems with insufficient or poor-quality data**: ML relies heavily on data. If data is scarce, noisy, biased, or unrepresentative, models fail to generalize. For example, predicting rare events with limited historical data (*e.g.*, catastrophic asteroid impacts, spread of pandemic) is unreliable.
- **Problems requiring reasoning, understanding, or deep logic**. ML models approximate patterns but don't understand them. They lack reasoning and common sense unless explicitly designed (*e.g.*, symbolic AI).
- **Problems that involve subjective judgments or value-based decisions**. ML models don't "know" what's right or wrong -- they reflect patterns in the data, including biases.
- **Problems outside of distribution generalization**. A model trained on photos of cats can't accurately classify dogs if it never saw dogs. ML models interpolate between known data. They struggle with novel scenarios far outside the training set.


:::{keypoints}
- ML enables computers to learn patterns from data and make predictions or decisions **without being explicitly programmed**.
- AI, ML, and DL are closely related concepts, with ML being a subset of AI and DL being a subset of ML.
- AI history has experienced three major booms and two AI winters, driven by advances in algorithms, computing power, data, and changing expectations.
- ML applications are widespread across domains, including healthcare, science, engineering, finance, industry, and everyday life.
:::
