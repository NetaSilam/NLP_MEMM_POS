import numpy as np
from preprocessing import read_test
from tqdm import tqdm
from preprocessing import represent_input_with_features


def custom_softmax(x):
    """
    Custom implementation of softmax function
    Args:
        x: Input vector or matrix
    Returns:
        Softmax probabilities
    """
    # Shift input for numerical stability (avoid overflow)
    shifted_x = x - np.max(x)
    exp_x = np.exp(shifted_x)
    return exp_x / np.sum(exp_x)


def memm_viterbi(sentence, pre_trained_weights, feature2id, beam_width=5):
    """
    MEMM Viterbi implementation with beam search and optimizations
    Args:
        sentence: List of words [w_1, w_2, ..., w_n] including special tokens
        pre_trained_weights: Weights for the log-linear model
        feature2id: Feature2id object with feature mappings
        beam_width: Width of the beam for beam search (default: 5)

    Returns:
        List of predicted POS tags formatted to work with tag_all_test function
    """
    # Get all possible tags from feature statistics
    all_tags = list(feature2id.feature_statistics.tags)
    if "~" in all_tags:
        all_tags.remove("~")  # Remove end marker from tag options
    if "*" in all_tags:
        all_tags.remove("*")  # Remove start marker from tag options

    # Calculate the content length (excluding special tokens)
    n = len(sentence) - 3  # Subtract 2 for * markers at start and 1 for ~ at end

    # Performance optimization: pre-compute word-to-possible-tags mapping
    word_to_tags = {}
    for (word, tag) in feature2id.feature_to_idx.get("f100", {}):
        if word not in word_to_tags:
            word_to_tags[word] = set()
        word_to_tags[word].add(tag)

    # Initialize pi (probabilities) and bp (backpointers)
    pi = {}
    bp = {}

    # Special start case - set probability 1.0 for the start state
    pi[(1, "*", "*")] = 0.0  # Using log probabilities, log(1.0) = 0.0

    # Initialize S_k (tags possible at each position)
    S = []
    S.append({"*"})  # S[0]
    S.append({"*"})  # S[1]

    # For each position, determine possible tags
    for k in range(2, n + 2):  # Position 2 to n+1
        word = sentence[k]
        # Use word-specific tags if available, otherwise use all tags
        if word in word_to_tags:
            S.append(word_to_tags[word])
        else:
            # For unknown words, use common tags based on word properties
            if word and word[0].isupper():
                S.append({"NNP", "NN", "JJ"})  # Capitalized words likely proper nouns
            elif word and any(c.isdigit() for c in word):
                S.append({"CD", "NN"})  # Words with digits likely numbers or nouns
            else:
                S.append(set(all_tags))  # All tags for other unknown words

    # Precompute feature weights for efficiency
    feature_weights = {}

    # Forward pass with beam search
    for k in range(2, n + 2):  # Start from position 2 (after ** markers)
        candidates = []

        # For each tag bigram (u,v) at positions k-1 and k
        for u in S[k - 1]:
            for v in S[k]:
                max_log_prob = float('-inf')
                max_t = None

                # Consider all preceding tags t
                for t in S[k - 2]:
                    # Create history tuple: (c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word)
                    history = (
                        sentence[k], v,
                        sentence[k - 1], u,
                        sentence[k - 2], t,
                        sentence[k + 1] if k + 1 < len(sentence) else "~"
                    )

                    # Get log probability of previous state
                    prev_log_prob = pi.get((k - 1, t, u))
                    if prev_log_prob is None:
                        continue

                    # Compute features and score for this transition
                    feature_key = (sentence[k], v, sentence[k - 1], u, sentence[k - 2], t)
                    if feature_key not in feature_weights:
                        # Get features for this history
                        features = represent_input_with_features(history, feature2id.feature_to_idx)

                        # Calculate score
                        score = sum(pre_trained_weights[idx] for idx in features)
                        feature_weights[feature_key] = score
                    else:
                        score = feature_weights[feature_key]

                    # Calculate log probability
                    current_log_prob = prev_log_prob + score

                    # Update max if better
                    if current_log_prob > max_log_prob:
                        max_log_prob = current_log_prob
                        max_t = t

                # If we found a valid path
                if max_log_prob != float('-inf'):
                    pi[(k, u, v)] = max_log_prob
                    bp[(k, u, v)] = max_t
                    candidates.append((u, v, max_log_prob))

        # Apply beam search - keep only top beam_width candidates
        if candidates:
            # Sort by score (descending)
            candidates.sort(key=lambda x: x[2], reverse=True)
            # Keep only top beam_width candidates
            top_candidates = candidates[:beam_width]

            # Update S[k-1] and S[k] for the next iteration
            S[k - 1] = set([u for u, _, _ in top_candidates])
            S[k] = set([v for _, v, _ in top_candidates])

    # Find the best final tag sequence
    max_log_prob = float('-inf')
    max_u, max_v = None, None

    # Find the best (u,v) ending
    for u in S[n]:
        for v in S[n + 1]:
            if (n + 1, u, v) in pi and pi[(n + 1, u, v)] > max_log_prob:
                max_log_prob = pi[(n + 1, u, v)]
                max_u, max_v = u, v

    # Handle case when no valid sequence is found
    if max_u is None or max_v is None:
        # Fallback to most likely tags
        tags = ["NN"] * n  # Initialize with default fallback tags
        for i in range(n):
            word = sentence[i + 2]  # +2 to skip the ** markers
            if word in word_to_tags:
                # Get most frequent tag for this word
                tags[i] = max(word_to_tags[word],
                              key=lambda tag: feature2id.feature_statistics.tags_counts.get(tag, 0))
            else:
                # If no tag data found, use the fallback NN tag
                tags[i] = "NN"

        # Return in format expected by tag_all_test [*, *] + tags
        return ["*"] + tags

    # Backtracking to reconstruct the tag sequence
    tags = [""] * n
    tags[n - 2] = max_u
    tags[n - 1] = max_v

    # Backtrack using the bp pointers
    for k in range(n - 3, -1, -1):
        prev_tag = bp.get((k + 4, tags[k + 1], tags[k + 2]))
        if prev_tag is None:
            # If backpointer is missing, use the most likely tag for this word
            word = sentence[k + 2]  # +2 to skip the ** markers
            if word in word_to_tags:
                tags[k] = max(word_to_tags[word],
                              key=lambda tag: feature2id.feature_statistics.tags_counts.get(tag, 0))
            else:
                tags[k] = "NN"  # Default fallback to NN for unknown words
        else:
            tags[k] = prev_tag

    # Return exactly one "*" token followed by the actual tags
    return ["*"] + tags


def tag_all_test(test_path, pre_trained_weights, feature2id, predictions_path, beam_width):
    tagged = "test" in test_path
    test = read_test(test_path, tagged=tagged)

    output_file = open(predictions_path, "a+")

    for k, sen in tqdm(enumerate(test), total=len(test)):
        sentence = sen[0]
        pred = memm_viterbi(sentence, pre_trained_weights, feature2id, beam_width=beam_width)[1:]
        sentence = sentence[2:]
        for i in range(len(pred)):
            if i > 0:
                output_file.write(" ")
            output_file.write(f"{sentence[i]}_{pred[i]}")
        output_file.write("\n")
