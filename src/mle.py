'''
This file implements MLE unigram, bigram, trigram language model without smoothing.
'''

import math
from collections import Counter

# Data loading & preprossesing
def read_data(path):
    '''
    Read the file line ny line.
    Each line in file contains a whitespaced tokenized sentence.
    It returns the list of tokens.
    '''
    sentences = []

    with open(path, 'r', encoding="utf-8") as file:
        for line in file:
            tokens = line.strip().split()
            if not tokens:
                continue
            sentences.append(tokens)
    
    return sentences


def add_start_stop(sentences):
    '''
    Add <START> at the beginning of the sentence and 
    add <STOP> at the end of the sentence
    '''
    result = []

    for s in sentences:
        result.append(["<START>"] + s + ["<STOP>"])

    return result


# Vocabulary & <UNK> handling
def build_vocabulary(sentences):
    '''
    Build vocabulary from training sentences.
    Allow all the tokens with count >= min_count
    '''
    counts = Counter()
    min_count = 3

    for word in sentences:
        for w in word:
            if w == "<START>":
                continue
            counts[w] += 1

    vocab = set()
    for w, c in counts.items():
        if c >= min_count:
            vocab.add(w)

    vocab.add("<UNK>")
    vocab.add("<START>")

    return vocab, counts



def convert_to_unk(sentences, vocab):
    '''
    Convert tokens that are not in vocab with <UNK>
    '''
    updated_sentence = []

    for word in sentences:
        updated_s = []
        for w in word:
            if w in vocab:
                updated_s.append(w)
            else:
                updated_s.append("<UNK>")

        updated_sentence.append(updated_s)

    return updated_sentence


# n-gram MLE
def compute_ngram(sentences, n):
    '''
    Compute n-gram (unigram, bigram, trigram) from the sentences and (n-1)gram context count
    It returns Counter mapping ngram tuple to counts, and
    Counter mapping context tuple to counts
    '''
    ngram_counts = Counter() 
    context_counts = Counter()

    # unigram
    if n == 1:
        for word in sentences:
            for w in word:
                if w == '<START>':
                    continue
                ngram = (w,)
                ngram_counts[ngram] += 1
                # unigram context is always empty tuple
                context_counts[()] += 1  

    # bigram, trigram (n>=2)
    else:
        for word in sentences:
            # starting at index n-1 so there us a full history 
            for i in range(n - 1, len(word)):

                # extract ngram window as a tuple
                # context is (n-1)gram
                ngram = tuple(word[i - n + 1: i + 1])
                context = ngram[:-1]

                ngram_counts[ngram] += 1
                context_counts[context] += 1

    return ngram_counts, context_counts


def MLE_estimate(ngram, ngram_counts, context_counts):
    '''
    Computes MLE estime: P(wi | history) = count(ngram) / count(history)
    '''
    context = ngram[:-1]

    # count of the ngram 
    c_ngram = ngram_counts.get(ngram, 0)

    # count of the context
    c_context = context_counts.get(context, 0)

    if c_ngram == 0 or c_context == 0:
        return 0.0
    
    # mle probability 
    mle = c_ngram / c_context

    return mle


# Perplexity Computation
def unigram_perplexity(sentences, uni_counts, uni_context_counts):
    '''
    Computes unigram perplexity
    M = the total of tokens including <STOP>, excluding <START>
    '''
    log_prob = 0.0
    M = 0

    for word in sentences:
        for w in word:
            if w == "<START>":
                continue
            ngram = (w,)
            prob = MLE_estimate(ngram, uni_counts, uni_context_counts)
            if prob == 0.0:
                return float('inf')
            log_prob += math.log2(prob)
            M += 1

    perplexity = 2 ** (-log_prob / M)

    return perplexity


def bigram_perplexity(sentences, bi_counts, bi_context_counts):
    '''
    Computes bigram perplexity
    '''
    log_prob = 0.0
    M = 0

    for word in sentences:

        # word: <START> w1 w2...<STOP>
        for i in range(1, len(word)):
            w_prev = word[i - 1]
            w = word[i]
            bigram = (w_prev, w)
            prob = MLE_estimate(bigram, bi_counts, bi_context_counts)
            if prob == 0.0:
                return float('inf')
            log_prob += math.log2(prob)
            M += 1

    perplexity = 2 ** (-log_prob / M)

    return perplexity


def trigram_perplexity(sentences, tri_counts, tri_context_counts, bi_counts, bi_context_counts):
    '''
    Computes trigram perplexity
    '''
    log_prob = 0.0
    M = 0

    for word in sentences:
        if len(word) < 2:
            continue

        # bigram propbability
        w1 = word[1]
        bigram = (word[0], w1)
        prob = MLE_estimate(bigram, bi_counts, bi_context_counts)
        if prob == 0.0:
            return float('inf')
        log_prob += math.log2(prob)
        M += 1    

        for i in range(2, len(word)):
            trigram = (word[i - 2], word[i - 1], word[i])
            prob = MLE_estimate(trigram, tri_counts, tri_context_counts)

            if prob == 0.0:
                return float('inf')
            log_prob += math.log2(prob)
            M += 1

    perplexity = 2 ** (-log_prob / M)

    return perplexity           


# main
def main():
    train_path = "../A2-Data/1b_benchmark.train.tokens"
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


    debug = add_start_stop(read_data("../A2-Data/debug.txt"))
    debug = convert_to_unk(debug, vocab)

    print("\n=== DEBUG FILE (HDTV .) ===")
    u_debug = unigram_perplexity(debug, uni_counts, uni_ctx)
    b_debug = bigram_perplexity(debug, bi_counts, bi_ctx)
    t_debug = trigram_perplexity(debug, tri_counts, tri_ctx, bi_counts, bi_ctx)

    print("Unigram:", u_debug)
    print("Bigram:", b_debug)
    print("Trigram:", t_debug)


    # 4. Compute perplexities for each model on train/dev/test
    print("\n=== Unigram ===")
    u_train = unigram_perplexity(train, uni_counts, uni_ctx)
    u_dev = unigram_perplexity(dev, uni_counts, uni_ctx)
    u_test = unigram_perplexity(test, uni_counts, uni_ctx)
    print(f"train: {u_train:.2f}, dev: {u_dev:.2f}, test: {u_test:.2f}")

    print("\n=== Bigram ===")
    b_train = bigram_perplexity(train, bi_counts, bi_ctx)
    b_dev = bigram_perplexity(dev, bi_counts, bi_ctx)
    b_test = bigram_perplexity(test, bi_counts, bi_ctx)
    print(f"train: {b_train:.2f}, dev: {b_dev:.2f}, test: {b_test:.2f}")

    print("\n=== Trigram ===")
    t_train = trigram_perplexity(train, tri_counts, tri_ctx, bi_counts, bi_ctx)
    t_dev = trigram_perplexity(dev, tri_counts, tri_ctx, bi_counts, bi_ctx)
    t_test = trigram_perplexity(test, tri_counts, tri_ctx, bi_counts, bi_ctx)
    print(f"train: {t_train:.2f}, dev: {t_dev:.2f}, test: {t_test:.2f}")


if __name__ == "__main__":
    main() 


         