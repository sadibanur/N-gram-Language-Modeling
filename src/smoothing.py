'''
This file implement linear interpolation smoothing between the MLE unigram, bigram, and trigram models.
'''

import math
from mle import (
    read_data,
    add_start_stop,
    build_vocabulary,
    convert_to_unk,
    compute_ngram,
    MLE_estimate
)


def linear_interpolation(sentence, i, uni_counts, uni_context, bi_counts, 
                         bi_context, tri_counts, tri_context, lambdas):
    '''
    Compute smoothed probability for token at position i in sentence
    using linear interpolation of unigram, bigram,and trigram MLE models
    '''
    lambda1, lambda2, lambda3 = lambdas
    w = sentence[i]

    # unigram probability 
    p1 = MLE_estimate((w,), uni_counts, uni_context)

    # bigram probability
    if i >= 1:
        bigram = (sentence[i - 1], w)
        p2 = MLE_estimate(bigram, bi_counts, bi_context)
    else:
        p2 = 0.0

    # trigram probability 
    if i >= 2:
        trigram = (sentence[i - 2], sentence[i - 1], w)
        p3 = MLE_estimate(trigram, tri_counts, tri_context)
    elif i >= 1:
        # When i=1, use bigram as if it were a trigram context
        bigram = (sentence[i - 1], w)
        p3 = MLE_estimate(bigram, bi_counts, bi_context)
    else:
        p3 = 0.0

    # linear interpolation
    prob = lambda1 * p1 + lambda2 * p2 + lambda3 * p3

    return prob

    

def interpolate_perplexity(sentences, uni_counts, uni_context, 
                           bi_counts, bi_context, tri_counts,
                           tri_context, lambdas):
    '''
    Compute perplexity of smoothed model with linear interpolation on 
    a list of sentences.
    '''
    log_prob = 0.0
    M = 0

    for sent in sentences:
        # skip index 0 because that's <START>
        for i in range(1, len(sent)):
            w = sent[i]
            prob = linear_interpolation(sent, i, uni_counts, uni_context, 
                                          bi_counts, bi_context, tri_counts,
                                          tri_context, lambdas)
            if prob == 0.0:
                return float("inf")
            
            log_prob += math.log2(prob)
            M += 1
    
    perplexity = 2 ** (-log_prob / M)

    return perplexity

# main
def main():
    train_path = "../A2-Data/1b_benchmark.train.tokens"
    #train_path = "../A2-Data/1b_benchmark.train_half.tokens"
    #train_path = "../A2-Data/1b_benchmark.train_half_rand4.tokens"
    dev_path = "../A2-Data/1b_benchmark.dev.tokens"
    test_path = "../A2-Data/1b_benchmark.test.tokens"

    # Load data and add <START>, <STOP>
    print("Loading data...")
    train = add_start_stop(read_data(train_path))
    dev = add_start_stop(read_data(dev_path))
    test = add_start_stop(read_data(test_path))

    # Build vocabulary on train, replace rare words with <UNK>
    print("Building vocabulary...")
    vocab, counts = build_vocabulary(train)

    print(f"Vocab size (including <UNK> and <STOP>, excluding <START>): {len(vocab)-1}")

    train = convert_to_unk(train, vocab)
    dev = convert_to_unk(dev, vocab)
    test = convert_to_unk(test, vocab)

    # Get n-gram counts for n = 1, 2, 3
    print("Computing n-gram counts...")
    uni_counts, uni_ctx = compute_ngram(train, 1)
    bi_counts, bi_ctx = compute_ngram(train, 2)
    tri_counts, tri_ctx = compute_ngram(train, 3)

    print("\n=== DEBUG FILE (HDTV .) ===")
    debug = add_start_stop(read_data("../A2-Data/debug.txt"))
    debug = convert_to_unk(debug, vocab)
    debug_lambdas = (0.1, 0.3, 0.6)
    debug_perplexity = interpolate_perplexity(debug, uni_counts, uni_ctx, bi_counts,
                                              bi_ctx, tri_counts, tri_ctx, debug_lambdas)
    print(f"λ = {debug_lambdas}, debug perplexity: {debug_perplexity:.1f}")

    # Perplexity score for 5 different sets of lambdas
    lambda_sets = [(0.3, 0.3, 0.4),
                   (0.1, 0.3, 0.6),
                   (0.2, 0.2, 0.6),
                   (0.2, 0.4, 0.4),
                   (0.4, 0.3, 0.3)]
    
    print("\n=== Interpolated perplexities (train/dev) on different 5 different sets of lambdas ===")
    all_perplexities = []

    for lambdas in lambda_sets:
        train_perplexity = interpolate_perplexity(train, uni_counts, uni_ctx,
                                                  bi_counts, bi_ctx, tri_counts,
                                                  tri_ctx, lambdas)
        dev_perplexity = interpolate_perplexity(dev, uni_counts, uni_ctx,
                                                  bi_counts, bi_ctx, tri_counts,
                                                  tri_ctx, lambdas)
        
        all_perplexities.append((lambdas, train_perplexity, dev_perplexity))
        print(
            f"λ = {lambdas}: "
            f"train perplexity = {train_perplexity:.2f}, "
            f"dev perplexity = {dev_perplexity:.2f}"
        )
    
    # Best lambda based on dev perplexity
    best_lambdas, best_train_perplexity, best_dev_perplexity = min(
        all_perplexities, key = lambda x: x[2])
    
    print(
        f"Best λ = {best_lambdas}, "
        f"train perplexity = {best_train_perplexity:.2f}, "
        f"dev perplexity = {best_dev_perplexity:.2f}"
    )

    # Evaluate on test with best lambda
    test_perplexity = interpolate_perplexity(test, uni_counts, uni_ctx,
                                             bi_counts, bi_ctx, tri_counts,
                                             tri_ctx, best_lambdas)

    print("\n=== Test perplexity with chosen λ ===")
    print(f"test perplexity = {test_perplexity:.2f}")


if __name__ == "__main__":
    main()

