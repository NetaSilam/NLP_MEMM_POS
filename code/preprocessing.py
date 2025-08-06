from scipy import sparse
from collections import OrderedDict, defaultdict
import numpy as np
from typing import List, Dict, Tuple


WORD = 0
TAG = 1


class FeatureStatistics:
    def __init__(self):
        self.n_total_features = 0  # Total number of features accumulated

        # Init all features dictionaries
        feature_dict_list = ["f100", "f101", "f102", "f103", "f104", "f105", "f106", "f107",
                             "f108", "f109", "f110", "f111", "f112", "f113", "f114", "f115",
                             "f116", "f117", "f118", "f119", "f120", "f121", "f122", "f123",
                             "f124", "f125", "f126", "f127"]  # the feature classes used in the code
        self.feature_rep_dict = {fd: OrderedDict() for fd in feature_dict_list}
        '''
        A dictionary containing the counts of each data regarding a feature class. For example in f100, would contain
        the number of times each (word, tag) pair appeared in the text.
        '''
        self.tags = set()  # a set of all the seen tags
        self.tags.add("~")
        self.tags_counts = defaultdict(int)  # a dictionary with the number of times each tag appeared in the text
        self.words_count = defaultdict(int)  # a dictionary with the number of times each word appeared in the text
        self.histories = []  # a list of all the histories seen at the test

    def get_word_tag_pair_count(self, file_path) -> None:
        """
            Extract out of text all word/tag pairs
            @param: file_path: full path of the file to read
            Updates the histories list
        """
        with open(file_path) as file:
            for line in file:
                if line[-1:] == "\n":
                    line = line[:-1]
                split_words = line.split(' ')
                for word_idx in range(len(split_words)):
                    cur_word, cur_tag = split_words[word_idx].split('_')
                    prev_word = split_words[word_idx - 1].split('_')[0] if word_idx > 0 else "*"
                    prev_tag = split_words[word_idx - 1].split('_')[1] if word_idx > 0 else "*"
                    pp_tag = split_words[word_idx - 2].split('_')[1] if word_idx > 1 else "*"
                    next_word = split_words[word_idx + 1].split('_')[0] if word_idx + 1 < len(split_words) else "~"

                    self.tags.add(cur_tag)
                    self.tags_counts[cur_tag] += 1
                    self.words_count[cur_word] += 1

                    # f100
                    if (cur_word, cur_tag) not in self.feature_rep_dict["f100"]:
                        self.feature_rep_dict["f100"][(cur_word, cur_tag)] = 1
                    else:
                        self.feature_rep_dict["f100"][(cur_word, cur_tag)] += 1

                    # f101: Suffixes (length ≤ 4) + tag
                    for l in range(1, 5):
                        if len(cur_word) >= l:
                            suffix = cur_word[-l:]
                            key = (suffix, cur_tag)
                            self.feature_rep_dict["f101"][key] = self.feature_rep_dict["f101"].get(key, 0) + 1

                    # f102: Prefixes (length ≤ 4) + tag
                    for l in range(1, 5):
                        if len(cur_word) >= l:
                            prefix = cur_word[:l]
                            key = (prefix, cur_tag)
                            self.feature_rep_dict["f102"][key] = self.feature_rep_dict["f102"].get(key, 0) + 1

                    # f103: Previous two tags + current tag
                    key = (pp_tag, prev_tag, cur_tag)
                    self.feature_rep_dict["f103"][key] = self.feature_rep_dict["f103"].get(key, 0) + 1

                    # f104: Previous tag + current tag
                    key = (prev_tag, cur_tag)
                    self.feature_rep_dict["f104"][key] = self.feature_rep_dict["f104"].get(key, 0) + 1

                    # f105: Unigram tag (bias feature)
                    key = (cur_tag,)
                    self.feature_rep_dict["f105"][key] = self.feature_rep_dict["f105"].get(key, 0) + 1

                    # f106: Previous word + current tag
                    key = (prev_word, cur_tag)
                    self.feature_rep_dict["f106"][key] = self.feature_rep_dict["f106"].get(key, 0) + 1

                    # f107: Next word + current tag
                    key = (next_word, cur_tag)
                    self.feature_rep_dict["f107"][key] = self.feature_rep_dict["f107"].get(key, 0) + 1

                    # f108: Is punctuation
                    if cur_word in {".", ",", ":", "''", "``"} and cur_tag == cur_word:
                        key = (cur_word, cur_tag)
                        self.feature_rep_dict["f108"][key] = self.feature_rep_dict["f108"].get(key, 0) + 1

                    # f109: Contain capital letter
                    if any(char.isupper() for char in cur_word):
                        key = ("contains_uppercase", cur_tag)
                        self.feature_rep_dict["f109"][key] = self.feature_rep_dict["f109"].get(key, 0) + 1

                    # f110: Word length + tag
                    word_len = len(cur_word)
                    if word_len <= 3:
                        length_bucket = "short"
                    elif word_len <= 7:
                        length_bucket = "medium"
                    else:
                        length_bucket = "long"
                    key = (length_bucket, cur_tag)
                    self.feature_rep_dict["f110"][key] = self.feature_rep_dict["f110"].get(key, 0) + 1

                    # f111: Contain number
                    if any(char.isdigit() for char in cur_word):
                        key = ("contains_digit", cur_tag)
                        self.feature_rep_dict["f111"][key] = self.feature_rep_dict["f111"].get(key, 0) + 1

                    # f112: Context window features for Proper Nouns
                    if cur_word:
                        if prev_tag == "IN" and cur_word[0].isupper() and prev_word.lower() in {"in", "at", "of",
                                                                                                "from", "by"}:
                            key = ("after_preposition_cap", cur_tag)
                            self.feature_rep_dict["f112"][key] = self.feature_rep_dict["f112"].get(key, 0) + 1

                        if prev_tag == "DT" and cur_word[0].isupper():
                            key = ("det_cap", cur_tag)
                            self.feature_rep_dict["f112"][key] = self.feature_rep_dict["f112"].get(key, 0) + 1

                        if next_word and next_word.startswith("'s"):
                            key = ("before_possessive", cur_tag)
                            self.feature_rep_dict["f112"][key] = self.feature_rep_dict["f112"].get(key, 0) + 1

                        if prev_word.lower() in {"the", "a", "an"} and cur_word[0].isupper():
                            key = ("det_cap_word", cur_tag)
                            self.feature_rep_dict["f112"][key] = self.feature_rep_dict["f112"].get(key, 0) + 1

                    # f113: Word shape
                    key = (get_shape(cur_word), cur_tag)
                    self.feature_rep_dict["f113"][key] = self.feature_rep_dict["f113"].get(key, 0) + 1

                    # f114: Suffix patterns (e.g., ends with 'ed', 'ly')
                    if cur_word.lower().endswith("ed"):
                        key = ("ends_ed", cur_tag)
                        self.feature_rep_dict["f114"][key] = self.feature_rep_dict["f114"].get(key, 0) + 1
                    elif cur_word.lower().endswith("ly"):
                        key = ("ends_ly", cur_tag)
                        self.feature_rep_dict["f114"][key] = self.feature_rep_dict["f114"].get(key, 0) + 1

                    # f115: Lexical class features (determiners, conjunctions, modals)
                    common_determiners = {"the", "a", "an"}
                    common_conjunctions = {"and", "but", "or"}
                    common_modals = {"may", "should", "must", "can", "might"}

                    if cur_word.lower() in common_determiners:
                        key = ("is_determiner", cur_tag)
                        self.feature_rep_dict["f115"][key] = self.feature_rep_dict["f115"].get(key, 0) + 1
                    elif cur_word.lower() in common_conjunctions:
                        key = ("is_conjunction", cur_tag)
                        self.feature_rep_dict["f115"][key] = self.feature_rep_dict["f115"].get(key, 0) + 1
                    elif cur_word.lower() in common_modals:
                        key = ("is_modal", cur_tag)
                        self.feature_rep_dict["f115"][key] = self.feature_rep_dict["f115"].get(key, 0) + 1

                    # f116: Bigram word+tag pairs: (prev_word, prev_tag, cur_tag)
                    key = (prev_word, prev_tag, cur_tag)
                    self.feature_rep_dict["f116"][key] = self.feature_rep_dict["f116"].get(key, 0) + 1

                    # f117: Previous word is pronoun
                    if prev_word.lower() in {"he", "she", "they", "i", "we"}:
                        key = ("prev_pronoun", cur_tag)
                        self.feature_rep_dict["f117"][key] = self.feature_rep_dict["f117"].get(key, 0) + 1

                    # f118: Plural noun morphology features
                    if cur_word.lower().endswith("s") and not cur_word.lower().endswith("ss"):
                        key = ("ends_s_not_ss", cur_tag)
                        self.feature_rep_dict["f118"][key] = self.feature_rep_dict["f118"].get(key, 0) + 1
                    if cur_word.lower().endswith("es"):
                        key = ("ends_es", cur_tag)
                        self.feature_rep_dict["f118"][key] = self.feature_rep_dict["f118"].get(key, 0) + 1
                    if cur_word.lower().endswith("ies"):
                        key = ("ends_ies", cur_tag)
                        self.feature_rep_dict["f118"][key] = self.feature_rep_dict["f118"].get(key, 0) + 1
                    if cur_word.lower().endswith("men"):
                        key = ("ends_men", cur_tag)
                        self.feature_rep_dict["f118"][key] = self.feature_rep_dict["f118"].get(key, 0) + 1

                    # f119: Enhanced features for Proper Nouns (NNP)
                    if cur_word and len(cur_word) > 0:
                        is_sentence_start = prev_word in {"*", ".", "!", "?"} or pp_tag in {".", "!", "?"}

                        if cur_word[0].isupper() and not is_sentence_start:
                            key = ("mid_sentence_capital", cur_tag)
                            self.feature_rep_dict["f119"][key] = self.feature_rep_dict["f119"].get(key, 0) + 1

                        if cur_word.isupper() and len(cur_word) >= 2:
                            key = ("all_caps", cur_tag)
                            self.feature_rep_dict["f119"][key] = self.feature_rep_dict["f119"].get(key, 0) + 1

                        if any(char in cur_word for char in "-_.&"):
                            key = ("special_char_in_word", cur_tag)
                            self.feature_rep_dict["f119"][key] = self.feature_rep_dict["f119"].get(key, 0) + 1

                        if any(c.isalpha() for c in cur_word) and any(c.isdigit() for c in cur_word):
                            key = ("alphanumeric", cur_tag)
                            self.feature_rep_dict["f119"][key] = self.feature_rep_dict["f119"].get(key, 0) + 1

                        if len(cur_word) == 1 and cur_word.isupper():
                            key = ("single_uppercase", cur_tag)
                            self.feature_rep_dict["f119"][key] = self.feature_rep_dict["f119"].get(key, 0) + 1

                        if cur_word.startswith('-') and any(c.isdigit() for c in cur_word[1:]):
                            key = ("negative_number_entity", cur_tag)
                            self.feature_rep_dict["f119"][key] = self.feature_rep_dict["f119"].get(key, 0) + 1

                        if prev_word and prev_word[0].isupper() and cur_word[0].isupper():
                            key = ("cap_sequence", cur_tag)
                            self.feature_rep_dict["f119"][key] = self.feature_rep_dict["f119"].get(key, 0) + 1

                    # f120: Verb tense differentiation features
                    if cur_tag.startswith("VB"):
                        # Regular past tense patterns
                        if cur_word.lower().endswith("ed") and not cur_word.lower().endswith("eed"):
                            key = ("regular_past", cur_tag)
                            self.feature_rep_dict["f120"][key] = self.feature_rep_dict["f120"].get(key, 0) + 1

                        # Irregular past tense common patterns
                        irregular_past_patterns = {
                            "ought", "aught", "old", "ew", "ade", "oke", "ank", "ung", "ept", "ent"
                        }
                        for pattern in irregular_past_patterns:
                            if cur_word.lower().endswith(pattern):
                                key = (f"irregular_{pattern}", cur_tag)
                                self.feature_rep_dict["f120"][key] = self.feature_rep_dict["f120"].get(key, 0) + 1

                        # Context markers for past tense
                        if word_idx > 1:
                            prev_prev_word = split_words[word_idx - 2].split('_')[0].lower()
                            if prev_prev_word in {"had", "yesterday", "ago", "last", "before"}:
                                key = ("past_context", cur_tag)
                                self.feature_rep_dict["f120"][key] = self.feature_rep_dict["f120"].get(key, 0) + 1

                    # f121: Compound noun and adjective features
                    if cur_tag in ["NN", "NNS", "JJ"]:
                        # Check for hyphenated compounds
                        if "-" in cur_word:
                            key = ("hyphenated", cur_tag)
                            self.feature_rep_dict["f121"][key] = self.feature_rep_dict["f121"].get(key, 0) + 1

                            # Parts of hyphenated compounds
                            parts = cur_word.split("-")
                            if len(parts) == 2:
                                if parts[1].lower() in {"based", "like", "style", "free", "ready", "sized"}:
                                    key = ("compound_adj", cur_tag)
                                    self.feature_rep_dict["f121"][key] = self.feature_rep_dict["f121"].get(key, 0) + 1

                        # Common adjective endings
                        adj_endings = {"able", "ible", "al", "ful", "ic", "ious", "ish", "ive", "less", "ous"}
                        for ending in adj_endings:
                            if cur_word.lower().endswith(ending):
                                key = (f"adj_ending_{ending}", cur_tag)
                                self.feature_rep_dict["f121"][key] = self.feature_rep_dict["f121"].get(key, 0) + 1

                    # f122: Enhanced number features
                    if cur_tag == "CD" or any(c.isdigit() for c in cur_word):
                        # Number formats
                        if cur_word.isdigit():
                            length = len(cur_word)
                            key = (f"digit_len_{min(length, 6)}", cur_tag)  # Group by length, cap at 6
                            self.feature_rep_dict["f122"][key] = self.feature_rep_dict["f122"].get(key, 0) + 1

                        # Numbers with commas
                        if "," in cur_word and all(c.isdigit() or c == "," for c in cur_word):
                            key = ("number_with_commas", cur_tag)
                            self.feature_rep_dict["f122"][key] = self.feature_rep_dict["f122"].get(key, 0) + 1

                        # Decimal numbers
                        if "." in cur_word and all(c.isdigit() or c == "." for c in cur_word):
                            key = ("decimal_number", cur_tag)
                            self.feature_rep_dict["f122"][key] = self.feature_rep_dict["f122"].get(key, 0) + 1

                        # Number words
                        number_words = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                                        "ten",
                                        "hundred", "thousand", "million", "billion", "trillion"}
                        if cur_word.lower() in number_words:
                            key = ("number_word", cur_tag)
                            self.feature_rep_dict["f122"][key] = self.feature_rep_dict["f122"].get(key, 0) + 1

                    # f123: Case-normalized features for capitalizing contexts
                    if cur_word[0].isupper():
                        # Check if it's sentence-initial
                        is_sentence_initial = word_idx == 0 or split_words[word_idx - 1].split('_')[0] in {
                            '.', '!', '?'}

                        # Only use if not sentence-initial
                        if not is_sentence_initial:
                            key = ("mid_sentence_capital", cur_tag)
                            self.feature_rep_dict["f123"][key] = self.feature_rep_dict["f123"].get(key, 0) + 1

                        # For any capitalized word, create a lowercase version feature
                        lowercase_word = cur_word.lower()
                        key = (lowercase_word, cur_tag)
                        self.feature_rep_dict["f123"][key] = self.feature_rep_dict["f123"].get(key, 0) + 1

                    # f124: Enhanced features for adjective-noun disambiguation
                    if cur_tag in {"JJ", "NN", "NNS"}:
                        # Common adjective endings
                        adj_endings = {"ous", "ful", "less", "ish", "like", "ical", "able", "ible"}
                        for ending in adj_endings:
                            if cur_word.lower().endswith(ending):
                                key = (f"adj_suffix_{ending}", cur_tag)
                                self.feature_rep_dict["f124"][key] = self.feature_rep_dict["f124"].get(key, 0) + 1

                        # Position-based features
                        if pp_tag == "DT" and prev_tag == "JJ":
                            key = ("det_adj_current", cur_tag)
                            self.feature_rep_dict["f124"][key] = self.feature_rep_dict["f124"].get(key, 0) + 1

                    # f125: Enhanced verb form features
                    if cur_tag.startswith("VB"):
                        # Check for modal context
                        if pp_tag == "MD":
                            key = ("after_modal", cur_tag)
                            self.feature_rep_dict["f125"][key] = self.feature_rep_dict["f125"].get(key, 0) + 1

                        # "to" infinitive
                        if pp_tag == "TO":
                            key = ("to_infinitive", cur_tag)
                            self.feature_rep_dict["f125"][key] = self.feature_rep_dict["f125"].get(key, 0) + 1

                        # Continuous tense
                        if prev_word.lower() in {"am", "is", "are", "was", "were", "be", "been",
                                                 "being"} and cur_word.lower().endswith("ing"):
                            key = ("continuous_tense", cur_tag)
                            self.feature_rep_dict["f125"][key] = self.feature_rep_dict["f125"].get(key, 0) + 1

                        # Perfect tense
                        if prev_word.lower() in {"have", "has", "had"} and (
                                cur_word.lower().endswith("ed") or cur_tag == "VBN"):
                            key = ("perfect_tense", cur_tag)
                            self.feature_rep_dict["f125"][key] = self.feature_rep_dict["f125"].get(key, 0) + 1

                        if cur_tag == "VBN" and pp_tag in {"VBD", "VBP", "VBZ"}:
                            key = ("aux_passive_context", cur_tag)
                            self.feature_rep_dict["f125"][key] = self.feature_rep_dict["f125"].get(key, 0) + 1

                        if prev_word.lower() in {"he", "she", "it"} and cur_tag == "VBZ":
                            key = ("singular_subj_agreement", cur_tag)
                            self.feature_rep_dict["f125"][key] = self.feature_rep_dict["f125"].get(key, 0) + 1

                        if cur_tag == "VBG" and prev_tag.startswith("NN"):
                            key = ("adj_like_vbg", cur_tag)
                            self.feature_rep_dict["f125"][key] = self.feature_rep_dict["f125"].get(key, 0) + 1

                    # f126: Enhanced verb subject agreement features
                    if cur_tag in {"VBP", "VBZ"}:
                        if prev_word.lower() in {"i", "we", "you", "they"}:
                            key = (f"first_plural_subj", cur_tag)
                            self.feature_rep_dict["f126"][key] = self.feature_rep_dict["f126"].get(key, 0) + 1
                        elif prev_word.lower() in {"he", "she", "it"}:
                            key = (f"third_singular_subj", cur_tag)
                            self.feature_rep_dict["f126"][key] = self.feature_rep_dict["f126"].get(key, 0) + 1

                    # f127: Enhanced adverb features
                    if cur_tag == "RB":
                        # Enhanced adverb detection
                        if cur_word.lower().endswith("ly"):
                            # Check for common -ly endings that are definitely adverbs
                            pure_adverbs = {"quickly", "slowly", "clearly", "obviously", "certainly", "definitely",
                                            "usually", "finally", "actually", "especially", "probably", "basically"}
                            if cur_word.lower() in pure_adverbs:
                                key = ("pure_adverb", cur_tag)
                                self.feature_rep_dict["f127"][key] = self.feature_rep_dict["f127"].get(key, 0) + 1

                        # Common adverbs without -ly
                        common_adverbs = {"very", "quite", "just", "so", "too", "now", "then", "here", "there",
                                          "always", "never", "often", "sometimes", "already", "almost", "even",
                                          "only", "again", "still", "also", "not", "yet", "well", "rather"}
                        if cur_word.lower() in common_adverbs:
                            key = ("common_non_ly_adverb", cur_tag)
                            self.feature_rep_dict["f127"][key] = self.feature_rep_dict["f127"].get(key, 0) + 1

                        # Positional features for adverbs
                        if next_word != "~" and "_" in next_word:
                            next_tag = next_word.split("_")[1]
                            if next_tag.startswith("VB") or next_tag == "JJ":
                                key = ("pre_verb_adj_adverb", cur_tag)
                                self.feature_rep_dict["f127"][key] = self.feature_rep_dict["f127"].get(key, 0) + 1

                        # Sentence-initial adverbs
                        if word_idx == 0 or prev_tag in {".", "!", "?"}:
                            key = ("sentence_initial", cur_tag)
                            self.feature_rep_dict["f127"][key] = self.feature_rep_dict["f127"].get(key, 0) + 1

                sentence = [("*", "*"), ("*", "*")]
                for pair in split_words:
                    sentence.append(tuple(pair.split("_")))
                sentence.append(("~", "~"))

                for i in range(2, len(sentence) - 1):
                    history = (
                        sentence[i][0], sentence[i][1], sentence[i - 1][0], sentence[i - 1][1], sentence[i - 2][0],
                        sentence[i - 2][1], sentence[i + 1][0])

                    self.histories.append(history)


class Feature2id:
    def __init__(self, feature_statistics: FeatureStatistics, threshold: int):
        """
        @param feature_statistics: the feature statistics object
        @param threshold: the minimal number of appearances a feature should have to be taken
        """
        self.feature_statistics = feature_statistics  # statistics class, for each feature gives empirical counts
        self.threshold = threshold  # feature count threshold - empirical count must be higher than this

        self.n_total_features = 0  # Total number of features accumulated

        # Init all features dictionaries
        self.feature_to_idx = {
            "f100": OrderedDict(),
            "f101": OrderedDict(),
            "f102": OrderedDict(),
            "f103": OrderedDict(),
            "f104": OrderedDict(),
            "f105": OrderedDict(),
            "f106": OrderedDict(),
            "f107": OrderedDict(),
            "f108": OrderedDict(),
            "f109": OrderedDict(),
            "f110": OrderedDict(),
            "f111": OrderedDict(),
            "f112": OrderedDict(),
            "f113": OrderedDict(),
            "f114": OrderedDict(),
            "f115": OrderedDict(),
            "f116": OrderedDict(),
            "f117": OrderedDict(),
            "f118": OrderedDict(),
            "f119": OrderedDict(),
            "f120": OrderedDict(),
            "f121": OrderedDict(),
            "f122": OrderedDict(),
            "f123": OrderedDict(),
            "f124": OrderedDict(),
            "f125": OrderedDict(),
            "f126": OrderedDict(),
            "f127": OrderedDict(),
        }
        self.represent_input_with_features = OrderedDict()
        self.histories_matrix = OrderedDict()
        self.histories_features = OrderedDict()
        self.small_matrix = sparse.csr_matrix
        self.big_matrix = sparse.csr_matrix

    def get_features_idx(self) -> None:
        """
        Assigns each feature that appeared enough time in the train files an idx.
        Saves those indices to self.feature_to_idx
        """
        for feat_class in self.feature_statistics.feature_rep_dict:
            if feat_class not in self.feature_to_idx:
                continue
            for feat, count in self.feature_statistics.feature_rep_dict[feat_class].items():
                if count >= self.threshold:
                    self.feature_to_idx[feat_class][feat] = self.n_total_features
                    self.n_total_features += 1
        print(f"you have {self.n_total_features} features!")

    def calc_represent_input_with_features(self) -> None:
        """
        initializes the matrices used in the optimization process - self.big_matrix and self.small_matrix
        """
        big_r = 0
        big_rows = []
        big_cols = []
        small_rows = []
        small_cols = []
        for small_r, hist in enumerate(self.feature_statistics.histories):
            for c in represent_input_with_features(hist, self.feature_to_idx):
                small_rows.append(small_r)
                small_cols.append(c)
            for r, y_tag in enumerate(self.feature_statistics.tags):
                demi_hist = (hist[0], y_tag, hist[2], hist[3], hist[4], hist[5], hist[6])
                self.histories_features[demi_hist] = []
                for c in represent_input_with_features(demi_hist, self.feature_to_idx):
                    big_rows.append(big_r)
                    big_cols.append(c)
                    self.histories_features[demi_hist].append(c)
                big_r += 1
        self.big_matrix = sparse.csr_matrix((np.ones(len(big_rows)), (np.array(big_rows), np.array(big_cols))),
                                            shape=(len(self.feature_statistics.tags) * len(
                                                self.feature_statistics.histories), self.n_total_features),
                                            dtype=bool)
        self.small_matrix = sparse.csr_matrix(
            (np.ones(len(small_rows)), (np.array(small_rows), np.array(small_cols))),
            shape=(len(
                self.feature_statistics.histories), self.n_total_features), dtype=bool)


def get_shape(word):
    shape = ""
    for char in word:
        if char.isupper():
            shape += "X"
        elif char.islower():
            shape += "x"
        elif char.isdigit():
            shape += "d"
        else:
            shape += char
    return shape


def represent_input_with_features(history: Tuple, dict_of_dicts: Dict[str, Dict[Tuple[str, str], int]])\
        -> List[int]:
    """
        Extract feature vector in per a given history
        @param history: tuple{c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word}
        @param dict_of_dicts: a dictionary of each feature and the index it was given
        @return a list with all features that are relevant to the given history
    """
    c_word, c_tag, p_word, p_tag, pp_word, pp_tag, n_word = history
    features = []

    # f100
    if (c_word, c_tag) in dict_of_dicts["f100"]:
        features.append(dict_of_dicts["f100"][(c_word, c_tag)])

    # f101: suffixes of length 1-4
    for l in range(1, 5):
        if len(c_word) >= l:
            suffix = c_word[-l:]
            key = (suffix, c_tag)
            if key in dict_of_dicts["f101"]:
                features.append(dict_of_dicts["f101"][key])

    # f102: prefixes of length 1-4
    for l in range(1, 5):
        if len(c_word) >= l:
            prefix = c_word[:l]
            key = (prefix, c_tag)
            if key in dict_of_dicts["f102"]:
                features.append(dict_of_dicts["f102"][key])

    # f103: (pp_tag, p_tag, c_tag)
    key = (pp_tag, p_tag, c_tag)
    if key in dict_of_dicts["f103"]:
        features.append(dict_of_dicts["f103"][key])

    # f104: (p_tag, c_tag)
    key = (p_tag, c_tag)
    if key in dict_of_dicts["f104"]:
        features.append(dict_of_dicts["f104"][key])

    # f105: (c_tag,)
    key = (c_tag,)
    if key in dict_of_dicts["f105"]:
        features.append(dict_of_dicts["f105"][key])

    # f106: (p_word, c_tag)
    key = (p_word, c_tag)
    if key in dict_of_dicts["f106"]:
        features.append(dict_of_dicts["f106"][key])

    # f107: (n_word, c_tag)
    key = (n_word, c_tag)
    if key in dict_of_dicts["f107"]:
        features.append(dict_of_dicts["f107"][key])

    # f108: Is punctuation
    if c_word in {".", ",", ":", "''", "``"} and c_tag == c_word:
        key = (c_word, c_tag)
        if key in dict_of_dicts["f108"]:
            features.append(dict_of_dicts["f108"][key])

    # f109: Contain capital letter
    if any(char.isupper() for char in c_word):
        key = ("contains_uppercase", c_tag)
        if key in dict_of_dicts["f109"]:
            features.append(dict_of_dicts["f109"][key])

    # f110: Word length + tag
    word_len = len(c_word)
    if word_len <= 3:
        length_bucket = "short"
    elif word_len <= 7:
        length_bucket = "medium"
    else:
        length_bucket = "long"
    key = (length_bucket, c_tag)
    if key in dict_of_dicts["f110"]:
        features.append(dict_of_dicts["f110"][key])

    # f111: Numeric patterns
    if any(char.isdigit() for char in c_word):
        key = ("contains_digit", c_tag)
        if key in dict_of_dicts["f111"]:
            features.append(dict_of_dicts["f111"][key])

    # f112: Context-based features for proper nouns
    if c_word:
        # Word after specific prepositions often indicates named entity
        if p_tag == "IN" and c_word[0].isupper() and p_word.lower() in {"in", "at", "of", "from", "by"}:
            key = ("after_preposition_cap", c_tag)
            if key in dict_of_dicts.get("f112", {}):
                features.append(dict_of_dicts["f112"][key])

        # Words after determiners that are capitalized are likely proper nouns
        if p_tag == "DT" and c_word[0].isupper():
            key = ("det_cap", c_tag)
            if key in dict_of_dicts.get("f112", {}):
                features.append(dict_of_dicts["f112"][key])

        # Possessive context
        if n_word and n_word.startswith("'s"):
            key = ("before_possessive", c_tag)
            if key in dict_of_dicts.get("f112", {}):
                features.append(dict_of_dicts["f112"][key])

        # Words after common descriptors
        if p_word.lower() in {"the", "a", "an"} and c_word[0].isupper():
            key = ("det_cap_word", c_tag)
            if key in dict_of_dicts.get("f112", {}):
                features.append(dict_of_dicts["f112"][key])

    # f113: Word shape
    key = (get_shape(c_word), c_tag)
    if key in dict_of_dicts["f113"]:
        features.append(dict_of_dicts["f113"][key])

    # f114: Word ends with "ed" or "ly"
    lowered = c_word.lower()
    if lowered.endswith("ed"):
        key = ("ends_ed", c_tag)
        if key in dict_of_dicts["f114"]:
            features.append(dict_of_dicts["f114"][key])
    elif lowered.endswith("ly"):
        key = ("ends_ly", c_tag)
        if key in dict_of_dicts["f114"]:
            features.append(dict_of_dicts["f114"][key])

    # f115: Common lexical class words
    common_determiners = {"the", "a", "an"}
    common_conjunctions = {"and", "but", "or"}
    common_modals = {"may", "should", "must", "can", "might"}

    lowered = c_word.lower()
    if lowered in common_determiners:
        key = ("is_determiner", c_tag)
        if key in dict_of_dicts["f115"]:
            features.append(dict_of_dicts["f115"][key])
    elif lowered in common_conjunctions:
        key = ("is_conjunction", c_tag)
        if key in dict_of_dicts["f115"]:
            features.append(dict_of_dicts["f115"][key])
    elif lowered in common_modals:
        key = ("is_modal", c_tag)
        if key in dict_of_dicts["f115"]:
            features.append(dict_of_dicts["f115"][key])

    # f116: Bigram word+tag pairs
    key = (p_word, p_tag, c_tag)
    if key in dict_of_dicts["f116"]:
        features.append(dict_of_dicts["f116"][key])

    # f117: Previous word is pronoun
    if p_word.lower() in {"he", "she", "they", "i", "we"}:
        key = ("prev_pronoun", c_tag)
        if key in dict_of_dicts["f117"]:
            features.append(dict_of_dicts["f117"][key])

    # f118: Plural noun morphology features
    if c_word.lower().endswith("s") and not c_word.lower().endswith("ss"):
        key = ("ends_s_not_ss", c_tag)
        if key in dict_of_dicts["f118"]:
            features.append(dict_of_dicts["f118"][key])
    if c_word.lower().endswith("es"):
        key = ("ends_es", c_tag)
        if key in dict_of_dicts["f118"]:
            features.append(dict_of_dicts["f118"][key])
    if c_word.lower().endswith("ies"):
        key = ("ends_ies", c_tag)
        if key in dict_of_dicts["f118"]:
            features.append(dict_of_dicts["f118"][key])
    if c_word.lower().endswith("men"):
        key = ("ends_men", c_tag)
        if key in dict_of_dicts["f118"]:
            features.append(dict_of_dicts["f118"][key])

    # f119: Enhanced general proper noun features
    if c_word:
        # Basic capitalization pattern (not sentence start)
        is_sentence_start = p_word in {"*", ".", "!", "?"} or pp_tag in {".", "!", "?"}
        if len(c_word) > 0 and c_word[0].isupper() and not is_sentence_start:
            key = ("mid_sentence_capital", c_tag)
            if key in dict_of_dicts.get("f119", {}):
                features.append(dict_of_dicts["f119"][key])

        # Full uppercase words (acronyms)
        if c_word.isupper() and len(c_word) >= 2:
            key = ("all_caps", c_tag)
            if key in dict_of_dicts.get("f119", {}):
                features.append(dict_of_dicts["f119"][key])

        # Common patterns found in entity names
        # Special characters and patterns in proper nouns
        if any(char in c_word for char in "-_.&"):
            key = ("special_char_in_word", c_tag)
            if key in dict_of_dicts.get("f119", {}):
                features.append(dict_of_dicts["f119"][key])

        # Alphanumeric patterns - text with numbers is often a proper noun entity
        if any(c.isalpha() for c in c_word) and any(c.isdigit() for c in c_word):
            key = ("alphanumeric", c_tag)
            if key in dict_of_dicts.get("f119", {}):
                features.append(dict_of_dicts["f119"][key])

        # Single uppercase letter (often an abbreviation or initial)
        if len(c_word) == 1 and c_word.isupper():
            key = ("single_uppercase", c_tag)
            if key in dict_of_dicts.get("f119", {}):
                features.append(dict_of_dicts["f119"][key])

        # Numbers with special characters (often part numbers, versions, identifiers)
        if c_word.startswith('-') and any(c.isdigit() for c in c_word[1:]):
            key = ("negative_number_entity", c_tag)
            if key in dict_of_dicts.get("f119", {}):
                features.append(dict_of_dicts["f119"][key])

        # Capitalized sequences (multi-word names)
        if p_word and p_word[0].isupper() and c_word[0].isupper():
            key = ("cap_sequence", c_tag)
            if key in dict_of_dicts.get("f119", {}):
                features.append(dict_of_dicts["f119"][key])

    # f120: Verb tense differentiation
    if c_tag.startswith("VB"):
        if c_word.lower().endswith("ed") and not c_word.lower().endswith("eed"):
            key = ("regular_past", c_tag)
            if key in dict_of_dicts["f120"]:
                features.append(dict_of_dicts["f120"][key])
        for pattern in {"ought", "aught", "old", "ew", "ade", "oke", "ank", "ung", "ept", "ent"}:
            if c_word.lower().endswith(pattern):
                key = (f"irregular_{pattern}", c_tag)
                if key in dict_of_dicts["f120"]:
                    features.append(dict_of_dicts["f120"][key])
        if pp_word.lower() in {"had", "yesterday", "ago", "last", "before"}:
            key = ("past_context", c_tag)
            if key in dict_of_dicts["f120"]:
                features.append(dict_of_dicts["f120"][key])

    # f121: Compound and adjective morphology
    if c_tag in {"NN", "NNS", "JJ"}:
        if "-" in c_word:
            key = ("hyphenated", c_tag)
            if key in dict_of_dicts["f121"]:
                features.append(dict_of_dicts["f121"][key])
            parts = c_word.split("-")
            if len(parts) == 2 and parts[1].lower() in {"based", "like", "style", "free", "ready", "sized"}:
                key = ("compound_adj", c_tag)
                if key in dict_of_dicts["f121"]:
                    features.append(dict_of_dicts["f121"][key])
        for ending in {"able", "ible", "al", "ful", "ic", "ious", "ish", "ive", "less", "ous"}:
            if c_word.lower().endswith(ending):
                key = (f"adj_ending_{ending}", c_tag)
                if key in dict_of_dicts["f121"]:
                    features.append(dict_of_dicts["f121"][key])

    # f122: Enhanced number features
    if c_tag == "CD" or any(c.isdigit() for c in c_word):
        if c_word.isdigit():
            key = (f"digit_len_{min(len(c_word), 6)}", c_tag)
            if key in dict_of_dicts["f122"]:
                features.append(dict_of_dicts["f122"][key])
        if "," in c_word and all(c.isdigit() or c == "," for c in c_word):
            key = ("number_with_commas", c_tag)
            if key in dict_of_dicts["f122"]:
                features.append(dict_of_dicts["f122"][key])
        if "." in c_word and all(c.isdigit() or c == "." for c in c_word):
            key = ("decimal_number", c_tag)
            if key in dict_of_dicts["f122"]:
                features.append(dict_of_dicts["f122"][key])
        if c_word.lower() in {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                              "hundred", "thousand", "million", "billion", "trillion"}:
            key = ("number_word", c_tag)
            if key in dict_of_dicts["f122"]:
                features.append(dict_of_dicts["f122"][key])

    # f123: Case normalization features
    if c_word[0].isupper():
        is_sentence_initial = pp_word in {".", "!", "?"}
        if not is_sentence_initial:
            key = ("mid_sentence_capital", c_tag)
            if key in dict_of_dicts["f123"]:
                features.append(dict_of_dicts["f123"][key])
        lowercase_word = c_word.lower()
        key = (lowercase_word, c_tag)
        if key in dict_of_dicts["f123"]:
            features.append(dict_of_dicts["f123"][key])

    # f124: Enhanced features for adjective-noun disambiguation
    if c_tag in {"JJ", "NN", "NNS"}:
        # Common adjective endings
        adj_endings = {"ous", "ful", "less", "ish", "like", "ical", "able", "ible"}
        for ending in adj_endings:
            if c_word.lower().endswith(ending):
                key = (f"adj_suffix_{ending}", c_tag)
                if key in dict_of_dicts["f124"]:
                    features.append(dict_of_dicts["f124"][key])

        # Position-based features
        if pp_tag == "DT" and p_tag == "JJ":
            key = ("det_adj_current", c_tag)
            if key in dict_of_dicts["f124"]:
                features.append(dict_of_dicts["f124"][key])

    # f125: Enhanced verb form features
    if c_tag.startswith("VB"):
        # Check for modal context
        if pp_tag == "MD":
            key = ("after_modal", c_tag)
            if key in dict_of_dicts["f125"]:
                features.append(dict_of_dicts["f125"][key])

        # "to" infinitive
        if pp_tag == "TO":
            key = ("to_infinitive", c_tag)
            if key in dict_of_dicts["f125"]:
                features.append(dict_of_dicts["f125"][key])

        # Continuous tense
        if p_word.lower() in {"am", "is", "are", "was", "were", "be", "been", "being"} and c_word.lower().endswith(
                "ing"):
            key = ("continuous_tense", c_tag)
            if key in dict_of_dicts["f125"]:
                features.append(dict_of_dicts["f125"][key])

        # Perfect tense
        if p_word.lower() in {"have", "has", "had"} and (c_word.lower().endswith("ed") or c_tag == "VBN"):
            key = ("perfect_tense", c_tag)
            if key in dict_of_dicts["f125"]:
                features.append(dict_of_dicts["f125"][key])

        # Passive auxiliary context
        if pp_tag in {"VBD", "VBP", "VBZ"} and c_tag == "VBN":
            key = ("aux_passive_context", c_tag)
            if key in dict_of_dicts["f125"]:
                features.append(dict_of_dicts["f125"][key])

        # Subject-verb agreement cue
        if p_word.lower() in {"he", "she", "it"} and c_tag == "VBZ":
            key = ("singular_subj_agreement", c_tag)
            if key in dict_of_dicts["f125"]:
                features.append(dict_of_dicts["f125"][key])

        # Adjective-like VBG usage
        if p_tag.startswith("NN") and c_tag == "VBG":
            key = ("adj_like_vbg", c_tag)
            if key in dict_of_dicts["f125"]:
                features.append(dict_of_dicts["f125"][key])

    # f126: Enhanced verb contextual features
    if c_tag in {"VBP", "VBZ"}:
        if p_word.lower() in {"i", "we", "you", "they"}:
            key = (f"first_plural_subj", c_tag)
            if key in dict_of_dicts["f126"]:
                features.append(dict_of_dicts["f126"][key])
        elif p_word.lower() in {"he", "she", "it"}:
            key = (f"third_singular_subj", c_tag)
            if key in dict_of_dicts["f126"]:
                features.append(dict_of_dicts["f126"][key])

    # f127: Enhanced adverb features
    if c_tag == "RB":
        # Enhanced adverb detection
        if c_word.lower().endswith("ly"):
            pure_adverbs = {"quickly", "slowly", "clearly", "obviously", "certainly", "definitely",
                            "usually", "finally", "actually", "especially", "probably", "basically"}
            if c_word.lower() in pure_adverbs:
                key = ("pure_adverb", c_tag)
                if key in dict_of_dicts["f127"]:
                    features.append(dict_of_dicts["f127"][key])

    # Common adverbs that don't end in -ly
    common_adverbs = {"very", "quite", "just", "so", "too", "now", "then", "here", "there",
                      "always", "never", "often", "sometimes", "already", "almost", "even",
                      "only", "again", "still", "also", "not", "yet", "well", "rather"}
    if c_word.lower() in common_adverbs:
        key = ("common_non_ly_adverb", c_tag)
        if key in dict_of_dicts["f127"]:
            features.append(dict_of_dicts["f127"][key])

    # Positional features for adverbs
    if n_word != "~" and "_" in n_word:
        next_tag = n_word.split("_")[1]
        if next_tag.startswith("VB") or next_tag == "JJ":
            key = ("pre_verb_adj_adverb", c_tag)
            if key in dict_of_dicts["f127"]:
                features.append(dict_of_dicts["f127"][key])

    # Sentence-initial adverbs
    if c_tag == "RB":
        if p_word == "*" or p_tag in {".", "!", "?"}:
            key = ("sentence_initial", c_tag)
            if key in dict_of_dicts["f127"]:
                features.append(dict_of_dicts["f127"][key])

    return features


def preprocess_train(train_path, threshold, feature_filter=None):
    # Statistics
    statistics = FeatureStatistics()
    statistics.get_word_tag_pair_count(train_path)

    # Apply feature filtering if provided
    if feature_filter is not None:
        feature_filter(statistics)

    # feature2id
    feature2id = Feature2id(statistics, threshold)
    feature2id.get_features_idx()
    feature2id.calc_represent_input_with_features()
    print(feature2id.n_total_features)

    for dict_key in feature2id.feature_to_idx:
        print(dict_key, len(feature2id.feature_to_idx[dict_key]))
    return statistics, feature2id


def read_test(file_path, tagged=True) -> List[Tuple[List[str], List[str]]]:
    """
    reads a test file
    @param file_path: the path to the file
    @param tagged: whether the file is tagged (validation set) or not (test set)
    @return: a list of all the sentences, each sentence represented as tuple of list of the words and a list of tags
    """
    list_of_sentences = []
    with open(file_path) as f:
        for line in f:
            if line[-1:] == "\n":
                line = line[:-1]
            sentence = (["*", "*"], ["*", "*"])
            split_words = line.split(' ')
            for word_idx in range(len(split_words)):
                if tagged:
                    cur_word, cur_tag = split_words[word_idx].split('_')
                else:
                    cur_word, cur_tag = split_words[word_idx], ""
                sentence[WORD].append(cur_word)
                sentence[TAG].append(cur_tag)
            sentence[WORD].append("~")
            sentence[TAG].append("~")
            list_of_sentences.append(sentence)
    return list_of_sentences


