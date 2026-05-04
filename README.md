# Megatron-LM for Air-Gapped and Singularity Based Clusters

# Overview
Many national clusters are air-gapped (no internet access from compute nodes) and use singularity instead of docker. In this playbooks we show Megatron-LM examples for these setup.

# Getting Started
Every playbook has thorough instructions for setting up experiments and compute environment.

# Requirements
We assume:
- you have access to a cluster in a supercomputing center.
- you can login without issues.
- you have applied for compute time on the cluster and can run experiments.

# Playbooks
- [Train a Decoder-only Small Model for Machine Translation on Leonardo](00-mt-slm.md), a guide to setup your singularity image, tokenize your data and running training of a Small Language Model (SML) for Machine Translation (MT).
- [CLIP Pretraining on Leonardo](01-clip-mlm.md), a guide to train a CLIP dual-encoder model on domain-specific image-text data (ROCO radiology + Flickr30k) using Megatron-LM with weak scaling from 1 to 4 nodes.

# References
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [Singularity](https://docs.sylabs.io/guides/2.6/user-guide/index.html)

# License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details

