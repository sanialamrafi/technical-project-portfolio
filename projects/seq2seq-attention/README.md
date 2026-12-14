# Sequence-to-Sequence Translation with Attention

**Project type:** Applied NLP model experiment  
**Year:** 2026

## Goal

Explore how an encoder-decoder recurrent neural network can translate short French phrases into English, and inspect how attention weights align source tokens with decoder steps.

## Visual results

### Training loss

![Seq2Seq training loss across epochs](assets/training-loss.svg)

### Attention alignment

![Bahdanau attention alignment for an in-sample translation](assets/attention-heatmap.svg)

## What the visuals show

- The loss curve records the training objective across epochs for the documented run.
- The heatmap displays Bahdanau attention weights for one in-sample translation, with source words on the horizontal axis and decoder steps on the vertical axis.

## Scope

This is an experimental sequence-to-sequence model run with generated diagnostic visualizations. The heatmap is an in-sample illustration, not evidence of general translation quality. The original assignment notebook is not published because it contains student-specific material; this page preserves only the non-identifying visual outputs and a concise project summary.

## Concepts

Encoder-decoder GRU · Bahdanau attention · Tokenization · Training-loss analysis · Attention visualization

