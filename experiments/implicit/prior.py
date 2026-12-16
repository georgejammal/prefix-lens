"""Subtract a reference built from common non-name nouns before adding a class prior."""

from torch.nn.functional import normalize
import torch

COMMON = """book desk road shirt song table paper city money house tree lake street door table school
chair bridge station hotel wall hospital shop ticket glass box home car bus key letter house
pencil room bed hill beach night clock cup meal shoe garden child story song boat train ship
apple banana flower light teacher game truck wind day park grass phone water street radio town
hand camera bank garden food office person student art photo family school meal doctor card engine
movie hall page window plane machine teacher watch car gift floor pencil road note park music""".split()


def centered_prior(e, known, capital):
    W = e.m._lm_head.weight
    ids = [
        e.tok(" " + (k.title() if capital else k), add_special_tokens=False).input_ids
        for k in sorted(set(COMMON))
    ]
    refs = torch.stack([W[idx].float().mean(0) for idx in ids])
    return normalize(known.mean(0) - normalize(refs, dim=-1).mean(0), dim=-1)
