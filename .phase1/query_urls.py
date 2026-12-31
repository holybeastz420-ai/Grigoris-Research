"""Rebuild paired arXiv and OpenReview searches. Print links only."""
import argparse
from datetime import date
import re
from urllib.parse import urlencode

# Original query pairs. The optional third element marks the recency searches.
queries={
'M':[
 ('"multilinear operator networks"', 'Multilinear Operator Networks'),
 ('("quadratic networks" OR "polynomial neural networks" OR "quadratic neural networks") AND (rank OR expressivity OR expressiveness)', 'quadratic neural network rank'),
 ('("vertex cover" OR "independent sets") AND ("quadratic forms" OR "polynomial networks" OR "matrix spaces" OR "monomial ideals" OR "quadratic maps")', 'vertex cover quadratic forms'),
 ('("quadratic forms" OR "matrix spaces") AND ("isotropic subspaces" OR "simultaneous reduction" OR "isotropic space")', 'isotropic matrix spaces'),
 ('("common subspace" OR "shared subspace" OR "shared factors") AND (quadratic OR bilinear) AND (regression OR approximation OR compress*)','bilinear low rank pooling'),
 ('("quadratic" OR "multilinear" OR "polynomial") AND ("compression" OR "factorization") AND ("bilinear layers" OR "gated linear" OR "bilinear neural" OR "bilinear MLPs")','polynomial network expressivity'),
 ('("partial vertex cover" OR "maximum coverage") AND ("low rank" OR "subspace" OR "tensor" OR "projections")','tensor approximation subspace'),
 ('("polynomial networks" OR "bilinear networks" OR "bilinear MLP" OR "quadratic networks" OR "multilinear operator")', 'quadratic networks',1)
],
'E':[
 ('"exact extrapolation" AND ("quadratic" OR "polynomial" OR "neural tangent")','exact extrapolation'),
 ('("polynomial networks" OR "Hadamard product" OR "multiplicative neural") AND (extrapolation OR "neural tangent kernel")','extrapolation spectral bias Hadamard'),
 ('("neural tangent" OR "arc-cosine") AND (antipodal OR "even functions" OR "squared ReLU" OR "quadratic functions" OR "exact recovery")','neural tangent kernel extrapolation'),
 ('("kernel interpolation" OR "kernel regression") AND (sphere OR circle) AND (polynomial* OR aliasing OR reproduction)','kernel interpolation sphere'),
 ('("neural tangent" OR "polynomial networks") AND (extrapolat* OR counterexample OR "correction")','neural network extrapolation',1),
 ('("rank-one measurements" OR "quadratic measurements") AND ("symmetric matrices" OR "matrix sensing")', 'quadratic measurements recovery')
],
'S':[
 ('"spectral bias" AND (Hadamard OR "polynomial networks" OR multiplicative OR "product kernel")','spectral bias polynomial'),
 ('("neural tangent" OR "dot product kernels") AND (asymptotics OR eigenvalue*) AND (sphere OR spherical)','neural tangent spectrum'),
 ('("random features" OR "random Maclaurin") AND ("polynomial kernels" OR "product kernels") AND (variance OR concentration)','random features polynomial kernels'),
 ('("multiplicative networks" OR "Hadamard product" OR "multiplicative neural networks" OR "gated networks") AND ("infinite width" OR "finite width" OR "neural tangent" OR "signal propagation")','Hadamard product neural tangent'),
 ('("deep kernels" OR "compositional kernels" OR "neural kernels") AND ("spectral" OR "harmonic" OR "branching process")','spectral bias multiplicative'),
 ('("spectral bias" OR "neural tangent") AND (polynomial* OR spectral OR multiplicative)','spectral bias kernels',1)
],
'C':[
 ('"Poly-NL" OR "Poly-SA" OR "linear complexity self-attention"','linear complexity attention polynomials'),
 ('("linear attention" OR "fast weights" OR "associative recall") AND ("state size" OR "lower bound" OR "memory capacity" OR "diagonal")','linear attention state size'),
 ('("bilinear complexity" OR "tensor rank") AND ("symmetric matrix" OR "symmetric matrix-vector" OR "matrix-vector product")','symmetric matrix multiplication'),
 ('("self-attention" OR "linear attention") AND ("tensor rank" OR "expressivity" OR "expressive power") AND (linear OR cubic)','expressivity linear attention'),
 ('("linear attention" OR "fast weights") AND ("element-wise" OR "elementwise" OR "Hadamard" OR "diagonal" OR "sketch")','diagonal linear attention'),
 ('("linear attention" OR "associative recall") AND (capacity OR expressivity OR "lower bounds" OR compression)','linear attention memory capacity',1)
],
'A':[
 ('("probability flow" OR DDIM) AND ("hallucination" OR "hallucinations" OR "mode interpolation") AND diffusion','hallucinations diffusion DDIM'),
 ('("probability flow ODE" OR DDPM) AND ("SDE" OR stochasticity) AND ("score error" OR "approximation error" OR "error propagation")','diffusion ODE SDE score error'),
 ('diffusion AND ("stochastic sampling" OR "injecting noise" OR "stochasticity") AND ("deterministic" OR "Gaussian mixture" OR "error correction")','stochasticity diffusion sampling'),
 ('("reverse SDE" OR "probability flow" OR "stochastic interpolants") AND ("weak error" OR "total variation" OR "initialization error" OR "distribution shift" OR "initial distribution")','diffusion stochastic interpolants error'),
 ('("diffusion models") AND ("hallucination" OR "hallucinations") AND (theory OR modes OR mitigation OR manifold)','hallucinations diffusion models'),
 ('(DDIM OR "reverse SDE" OR "probability flow") AND (hallucination* OR "stochasticity" OR "score error" OR "error accumulation")','stochastic deterministic diffusion',1)
],
}


def urls(key, start, end):
    phrase, term, *recent = queries[key[0]][int(key[1:])]
    expr = re.sub(
        r'"[^"]+"|\b(?!OR\b|AND\b)[a-zA-Z_]+\*?',
        lambda m: "all:" + m[0],
        phrase,
    )
    if recent:
        expr = f"({expr}) AND submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"
    arxiv = urlencode(dict(search_query=expr, start=0, max_results=160, sortBy="relevance"))
    review = urlencode(dict(term=term, limit=100))
    return {
        "arXiv": "https://export.arxiv.org/api/query?" + arxiv,
        "OpenReview": "https://api2.openreview.net/notes/search?" + review,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", choices=list(queries), nargs="?")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 7, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 31))
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("Start must precede or equal end.")
    for topic in queries:
        if args.topic and topic != args.topic:
            continue
        for i in range(len(queries[topic])):
            key = topic + str(i)
            for source, url in urls(key, args.start, args.end).items():
                print(key, source, url, sep="\t")


if __name__ == "__main__":
    main()
