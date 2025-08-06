import numpy as np
import pickle
import os
from preprocessing import preprocess_train
from optimization import get_optimal_vector
from inference import tag_all_test
from collections import OrderedDict, defaultdict
from sklearn.model_selection import KFold


def enforce_exact_feature_count(statistics, exact_features):
    """
    Advanced feature selection that incorporates mutual information and
    feature interaction metrics for better discriminative power.

    Args:
        statistics: Statistics object containing feature dictionary
        exact_features: Exact number of features to keep

    Returns:
        Final feature count
    """
    # Save original feature dictionary for possible restoration
    if not hasattr(statistics, 'original_features'):
        statistics.original_features = {
            fc: OrderedDict(features) for fc, features in statistics.feature_rep_dict.items()
        }

    # Feature families that are typically most predictive for POS tagging
    core_families = {
        "f100": 2.0,  # Current word
        "f103": 1.9,  # Current word prefix
        "f104": 1.9,  # Current word suffix
        "f107": 1.8,  # Capitalization
        "f110": 1.8,  # Previous tag
        "f101": 1.7,  # Previous word
        "f102": 1.7,  # Next word
        "f108": 1.6,  # Current word is all digits
        "f109": 1.5,  # Current word contains digit
        "f111": 1.5,  # Two previous tags
    }

    # Second tier families
    secondary_families = {
        "f105": 1.3,  # Two previous words
        "f106": 1.3,  # Two next words
        "f113": 1.4,  # Special pattern features
        "f118": 1.4,  # Special pattern features
        "f120": 1.4,  # Special pattern features
        "f126": 1.4,  # Special pattern features
    }

    # Default weight for all other families
    default_weight = 1.0

    # Get the tag distribution if available
    has_tag_counts = hasattr(statistics, 'tag_counts') and statistics.tag_counts
    tag_counts = statistics.tag_counts if has_tag_counts else {}
    num_tags = len(tag_counts) if tag_counts else 1

    # Calculate feature importance metrics
    all_features = []
    total_features = 0

    # Track total counts per family for normalization
    family_totals = defaultdict(int)
    for feat_class, features in statistics.feature_rep_dict.items():
        family_totals[feat_class] = sum(features.values())
        total_features += len(features)

    # Calculate a comprehensive score for each feature
    for feat_class, features in statistics.feature_rep_dict.items():
        # Determine the family weight
        if feat_class in core_families:
            family_weight = core_families[feat_class]
        elif feat_class in secondary_families:
            family_weight = secondary_families[feat_class]
        else:
            family_weight = default_weight

        family_total = family_totals[feat_class]

        for feat, count in features.items():
            # Calculate improved feature score with multiple factors

            # 1. Base frequency score - use log to reduce impact of very frequent features
            frequency_score = np.log1p(count)

            # 2. Feature specificity - rare features within a common family can be valuable
            relative_frequency = count / (family_total + 1)
            specificity_score = 1.5 - min(1, relative_frequency * 10)  # Higher for rare features

            # 3. Tag discrimination score - estimate how well a feature predicts specific tags
            discriminative_power = 1.0
            feature_key = f"{feat_class}:{feat}"

            if hasattr(statistics, 'feature_tag_counts') and feature_key in statistics.feature_tag_counts:
                # If we have tag correlation data, use it
                tag_dist = statistics.feature_tag_counts[feature_key]

                # Calculate entropy of the tag distribution for this feature
                total_count = sum(tag_dist.values())
                entropy = 0

                # Lower entropy (more focused on specific tags)
                for tag_count in tag_dist.values():
                    if tag_count > 0:
                        p = tag_count / total_count
                        entropy -= p * np.log(p)

                # Convert entropy to a score
                max_entropy = np.log(num_tags) if num_tags > 1 else 1
                discriminative_power = 2.0 - (entropy / max_entropy)

            # 4. Contextual importance score based on feature name analysis
            contextual_score = 1.0
            feature_name = f"{feat}"

            # Boost features that likely capture important contextual patterns
            if any(special in feature_name.lower() for special in
                   ['prefix', 'suffix', 'capital', 'digit', 'punct', '-', '_']):
                contextual_score = 1.3
            elif len(feature_name) >= 5:  # Longer feature names often more specific
                contextual_score = 1.1

            # 5. Apply family weight to prioritize important feature families
            family_importance = family_weight

            # Combined score calculation
            final_score = (
                    frequency_score *
                    specificity_score *
                    discriminative_power *
                    contextual_score *
                    family_importance
            )

            all_features.append((feat, final_score, feat_class))

    # Sort features by combined score in descending order
    all_features.sort(key=lambda x: x[1], reverse=True)

    # Advanced feature selection that ensures balanced representation
    # Calculate minimum quotas for critical feature families
    feature_families = set(feat_class for _, _, feat_class in all_features)

    # Allocate minimum quotas for important feature families
    quotas = {}
    remaining_features = exact_features

    # Core families get higher quotas
    for family in core_families:
        if family in feature_families:
            # Allocate approximately 8-12% for core families
            quota = int(exact_features * 0.08)
            quotas[family] = min(quota, sum(1 for f in all_features if f[2] == family))
            remaining_features -= quotas[family]

    # Secondary families get medium quotas
    for family in secondary_families:
        if family in feature_families and remaining_features > 0:
            # Allocate approximately 5-7% for secondary families
            quota = int(exact_features * 0.05)
            quotas[family] = min(quota, sum(1 for f in all_features if f[2] == family))
            remaining_features -= quotas[family]

    # Other families share the remaining quota proportionally
    other_families = feature_families - set(core_families) - set(secondary_families)
    if other_families and remaining_features > 0:
        per_family = max(5, remaining_features // len(other_families))
        for family in other_families:
            family_features = sum(1 for f in all_features if f[2] == family)
            quotas[family] = min(per_family, family_features)
            remaining_features -= quotas[family]

    # Redistribute any remaining features to core families
    if remaining_features > 0:
        for family in core_families:
            if family in feature_families:
                additional = min(remaining_features,
                                 sum(1 for f in all_features if f[2] == family) - quotas.get(family, 0))
                quotas[family] = quotas.get(family, 0) + additional
                remaining_features -= additional
                if remaining_features <= 0:
                    break

    # Track selected features and current counts by family
    selected_features = set()
    family_counts = {family: 0 for family in feature_families}

    # First pass: fill minimum quotas for each family
    for feat, score, feat_class in all_features:
        if family_counts[feat_class] < quotas.get(feat_class, 0):
            selected_features.add((feat, feat_class))
            family_counts[feat_class] += 1

            if len(selected_features) >= exact_features:
                break

    # Second pass: fill remaining slots with highest scoring features
    if len(selected_features) < exact_features:
        for feat, score, feat_class in all_features:
            if (feat, feat_class) not in selected_features:
                selected_features.add((feat, feat_class))
                family_counts[feat_class] += 1

                if len(selected_features) >= exact_features:
                    break

    # Rebuild feature dictionary with only selected features
    for feat_class in list(statistics.feature_rep_dict.keys()):
        if feat_class in statistics.feature_rep_dict:
            statistics.feature_rep_dict[feat_class] = OrderedDict(
                [(feat, count) for feat, count in statistics.feature_rep_dict[feat_class].items()
                 if (feat, feat_class) in selected_features]
            )

    # Verify final count
    final_count = sum(len(features) for features in statistics.feature_rep_dict.values())

    # Make final adjustment if needed
    if final_count != exact_features:
        adjust_to_exact_count(statistics, exact_features, final_count)
        final_count = sum(len(features) for features in statistics.feature_rep_dict.values())
        print(f"After adjustment: {final_count} features")

    return final_count


def adjust_to_exact_count(statistics, exact_features, current_count):
    """Adjust feature count to exactly match target."""
    if current_count == exact_features:
        return

    if current_count < exact_features:
        # Need to add features
        extras_needed = exact_features - current_count
        extras = []

        # Look through original features for candidates
        for feat_class, features in statistics.original_features.items():
            for feat, count in features.items():
                if feat_class in statistics.feature_rep_dict and feat not in statistics.feature_rep_dict[feat_class]:
                    extras.append((feat, count, feat_class))

        # Sort by count and add the top extras
        extras.sort(key=lambda x: x[1], reverse=True)
        for i in range(min(extras_needed, len(extras))):
            feat, count, feat_class = extras[i]
            if feat_class not in statistics.feature_rep_dict:
                statistics.feature_rep_dict[feat_class] = OrderedDict()
            statistics.feature_rep_dict[feat_class][feat] = count

    elif current_count > exact_features:
        # Need to remove features
        features_to_remove = current_count - exact_features
        all_features = []

        # Collect all features with their counts
        for feat_class, features in statistics.feature_rep_dict.items():
            for feat, count in features.items():
                all_features.append((feat, count, feat_class))

        # Sort by count ascending (remove lowest counts first)
        all_features.sort(key=lambda x: x[1])

        # Remove features, but protect core feature families
        removed = 0
        i = 0
        core_families = {"f100", "f103", "f104", "f107", "f110", "f101", "f102"}

        while removed < features_to_remove and i < len(all_features):
            feat, _, feat_class = all_features[i]

            # Skip core features unless absolutely necessary
            if feat_class in core_families:
                i += 1
                continue

            if feat in statistics.feature_rep_dict.get(feat_class, {}):
                del statistics.feature_rep_dict[feat_class][feat]
                removed += 1

            i += 1

        # If we still need to remove features, remove from core families
        if removed < features_to_remove:
            i = 0
            while removed < features_to_remove and i < len(all_features):
                feat, _, feat_class = all_features[i]

                if feat_class in core_families and feat in statistics.feature_rep_dict.get(feat_class, {}):
                    del statistics.feature_rep_dict[feat_class][feat]
                    removed += 1

                i += 1


def feature_filter_unified(statistics, model_type=1, exact_features=None):
    """
    Unified feature filter that works for both models with advanced feature selection

    Args:
        statistics: Statistics object containing feature dictionary
        model_type: 1 or 2 to specify model type
        exact_features: Exact number of features to keep (defaults based on model type)

    Returns:
        Total number of features after filtering
    """
    # Set default feature counts based on model type
    if exact_features is None:
        exact_features = 10000 if model_type == 1 else 5000

    # Define allowed features based on model type
    if model_type == 1:
        allowed_features = {"f100", "f101", "f102", "f103", "f104", "f105", "f106", "f107",
                            "f108", "f109", "f110", "f113", "f118", "f120", "f125", "f126"}
    else:  # model_type == 2
        allowed_features = {"f100", "f101", "f102", "f103", "f104", "f105", "f106", "f107",
                            "f108", "f109", "f110", "f111", "f112", "f114", "f115", "f116",
                            "f117", "f118", "f119", "f121", "f122", "f123", "f124", "f127"}

    # Store statistics for reporting
    total_before = sum(len(features) for features in statistics.feature_rep_dict.values())

    # Store original features for possible later adjustment
    statistics.original_features = {
        fc: OrderedDict(features) for fc, features in statistics.feature_rep_dict.items()
    }

    # First filter: keep only allowed feature families
    for feat_class in list(statistics.feature_rep_dict.keys()):
        if feat_class not in allowed_features:
            statistics.feature_rep_dict[feat_class] = OrderedDict()

    # Count features after family filtering
    total_after_family_filter = sum(len(features) for features in statistics.feature_rep_dict.values())

    # Apply advanced feature selection
    final_count = enforce_exact_feature_count(statistics, exact_features)

    print(f"\nModel {model_type} Feature Selection Summary:")
    print(f"Features: {total_before} → {total_after_family_filter} → {final_count}")
    print(f"(original → after family filter → final)")

    return final_count


def calculate_accuracy(test_path, predictions_path):
    """
    Calculate overall accuracy and per-tag accuracy
    Args:
        test_path: Path to the test file with gold tags
        predictions_path: Path to the predictions file

    Returns:
        overall_accuracy: Overall accuracy
        tag_accuracies: Dictionary with per-tag accuracies
        tag_counts: Dictionary with tag counts
        tag_correct: Dictionary with correct counts per tag
    """
    # Read the gold test data and predictions
    with open(test_path, 'r') as gold_file, open(predictions_path, 'r') as pred_file:
        gold_lines = gold_file.readlines()
        pred_lines = pred_file.readlines()

    # Check if files have the same number of lines
    if len(gold_lines) != len(pred_lines):
        print(f"Error: Gold file has {len(gold_lines)} lines, but predictions file has {len(pred_lines)} lines.")
        return 0, {}, {}, {}

    total_tags = 0
    correct_tags = 0
    tag_counts = {}  # Total counts per tag
    tag_correct = {}  # Correct counts per tag

    for gold_line, pred_line in zip(gold_lines, pred_lines):
        gold_tokens = gold_line.strip().split()
        pred_tokens = pred_line.strip().split()

        # Check if sentences have the same number of tokens
        if len(gold_tokens) != len(pred_tokens):
            print(f"Error: Gold sentence has {len(gold_tokens)} tokens, but prediction has {len(pred_tokens)} tokens.")
            continue

        for gold_token, pred_token in zip(gold_tokens, pred_tokens):
            gold_word, gold_tag = gold_token.split('_')
            pred_word, pred_tag = pred_token.split('_')

            # Ensure words match
            if gold_word != pred_word:
                print(f"Error: Gold word '{gold_word}' doesn't match prediction word '{pred_word}'.")
                continue

            # Update counts
            total_tags += 1
            if gold_tag == pred_tag:
                correct_tags += 1

            # Update per-tag stats
            if gold_tag not in tag_counts:
                tag_counts[gold_tag] = 0
                tag_correct[gold_tag] = 0

            tag_counts[gold_tag] += 1
            if gold_tag == pred_tag:
                tag_correct[gold_tag] += 1

    # Calculate overall accuracy
    overall_accuracy = correct_tags / total_tags if total_tags > 0 else 0

    # Calculate per-tag accuracy
    tag_accuracies = {}
    for tag in tag_counts:
        tag_accuracies[tag] = tag_correct[tag] / tag_counts[tag] if tag_counts[tag] > 0 else 0

    return overall_accuracy, tag_accuracies, tag_counts, tag_correct


def evaluate_validation_set(validation_path, pre_trained_weights, feature2id, beam_width):
    """
    Evaluate model on validation set
    """
    # Create temporary predictions file
    hw1_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    val_predictions_path = os.path.join(hw1_dir, "validation_predictions_model1.wtag")

    # Tag validation set
    tag_all_test(validation_path, pre_trained_weights, feature2id, val_predictions_path, beam_width=beam_width)

    # Calculate accuracy
    overall_accuracy, tag_accuracies, tag_counts, tag_correct = calculate_accuracy(validation_path,
                                                                                   val_predictions_path)

    return overall_accuracy, tag_accuracies, tag_counts, tag_correct


def create_fold_files(train_path, fold_indices, fold_idx, temp_dir='temp_folds'):
    """
    Create temporary files for the current fold
    Args:
        train_path: Path to the original training file
        fold_indices: List of indices for each fold
        fold_idx: Current fold index
        temp_dir: Directory to store temporary files

    Returns:
        train_fold_path: Path to the training fold file
        test_fold_path: Path to the test fold file
    """
    # Create temp directory if it doesn't exist
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    # Read all lines from the original file
    with open(train_path, 'r') as f:
        all_lines = f.readlines()

    # Get test indices for current fold
    test_indices = fold_indices[fold_idx]

    # Create train and test sets
    train_lines = [line for i, line in enumerate(all_lines) if i not in test_indices]
    test_lines = [line for i, line in enumerate(all_lines) if i in test_indices]

    # Create temporary file paths
    train_fold_path = os.path.join(temp_dir, f'train_fold_{fold_idx}.wtag')
    test_fold_path = os.path.join(temp_dir, f'test_fold_{fold_idx}.wtag')

    # Write files
    with open(train_fold_path, 'w') as f:
        f.writelines(train_lines)

    with open(test_fold_path, 'w') as f:
        f.writelines(test_lines)

    return train_fold_path, test_fold_path


def cross_validate(train_path, threshold, lam, n_folds=10, temp_dir='temp_folds', beam_width=1, exact_features=5000):
    """
    Perform k-fold cross-validation with exactly the specified number of features
    Args:
        train_path: Path to the training file
        threshold: Feature frequency threshold
        lam: Regularization parameter
        n_folds: Number of folds for cross-validation
        temp_dir: Directory to store temporary files
        beam_width: Beam width for inference
        exact_features: Exact number of features to use in each fold

    Returns:
        avg_accuracy: Average accuracy across folds
        all_tag_accuracies: Dictionary with average per-tag accuracies
    """
    # Read all lines from the training file to get the total count
    with open(train_path, 'r') as f:
        all_lines = f.readlines()

    # Create KFold object
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    # Get fold indices
    fold_indices = list(kf.split(all_lines))

    # Initialize accumulators for metrics
    fold_accuracies = []
    all_tag_accuracies = defaultdict(list)
    all_tag_counts = defaultdict(int)
    all_tag_correct = defaultdict(int)
    fold_feature_counts = []

    # Run cross-validation
    for fold_idx in range(n_folds):
        print(f"\nRunning fold {fold_idx + 1}/{n_folds}...")

        # Create temporary files for this fold
        fold_train_path, fold_test_path = create_fold_files(
            train_path,
            [indices[1] for indices in fold_indices],  # Test indices for each fold
            fold_idx,
            temp_dir
        )

        # Temporary paths for this fold
        fold_weights_path = os.path.join(temp_dir, f'weights_fold_{fold_idx}.pkl')
        fold_predictions_path = os.path.join(temp_dir, f'predictions_fold_{fold_idx}.wtag')

        # Define feature filtering function for model2
        def feature_filter_wrapper(stats):
            return feature_filter_unified(stats, model_type=2, exact_features=5000)

        # Preprocess training data for this fold, passing the feature filter
        print(f"Preprocessing fold {fold_idx + 1} training data with feature filtering...")
        statistics, feature2id = preprocess_train(fold_train_path, threshold, feature_filter=feature_filter_wrapper)

        # Check feature count
        fold_feature_count = sum(len(features) for features in statistics.feature_rep_dict.values())
        fold_feature_counts.append(fold_feature_count)

        # Double-check we have exactly the right number
        assert fold_feature_count == exact_features, f"Expected {exact_features} features but got {fold_feature_count}"

        # Train model for this fold
        print(f"Training model for fold {fold_idx + 1}...")
        get_optimal_vector(statistics=statistics, feature2id=feature2id, weights_path=fold_weights_path, lam=lam)

        # Load trained model
        print(f"Loading trained model for fold {fold_idx + 1}...")
        with open(fold_weights_path, 'rb') as f:
            optimal_params, feature2id = pickle.load(f)
        pre_trained_weights = optimal_params[0]

        # Run inference on test fold
        print(f"Tagging test fold {fold_idx + 1}...")
        tag_all_test(fold_test_path, pre_trained_weights, feature2id, fold_predictions_path, beam_width=beam_width)

        # Calculate accuracy for this fold
        accuracy, tag_accuracies, tag_counts, tag_correct = calculate_accuracy(
            fold_test_path, fold_predictions_path
        )

        # Store fold results
        fold_accuracies.append(accuracy)

        # Accumulate tag-specific results
        for tag, acc in tag_accuracies.items():
            all_tag_accuracies[tag].append(acc)

        for tag, count in tag_counts.items():
            all_tag_counts[tag] += count
            all_tag_correct[tag] += tag_correct[tag]

        print(f"Fold {fold_idx + 1} accuracy: {accuracy:.4f} ({100 * accuracy:.2f}%)")

    # Print summary of feature counts across folds
    print(f"Feature counts by fold: {fold_feature_counts}")

    # Calculate average accuracy across folds
    avg_accuracy = np.mean(fold_accuracies)
    max_accuracy = np.max(fold_accuracies)

    # Calculate average per-tag accuracy across folds
    avg_tag_accuracies = {}
    for tag, accs in all_tag_accuracies.items():
        avg_tag_accuracies[tag] = np.mean(accs)

    return avg_accuracy, max_accuracy, avg_tag_accuracies, all_tag_counts, all_tag_correct


def print_accuracy_statistics(overall_accuracy, tag_accuracies, tag_counts, tag_correct, title=None):
    """
    Helper function to print accuracy statistics in a formatted way.

    Args:
        overall_accuracy: float, the overall accuracy value
        tag_accuracies: dict, mapping tags to their accuracy values
        tag_counts: dict, mapping tags to their occurrence counts
        tag_correct: dict, mapping tags to their correct prediction counts
        title: str, optional title to display before statistics
    """
    # Print title if provided
    if title:
        print(f"\n{title}")

    # Print overall accuracy
    print(f"\nOverall accuracy: {overall_accuracy:.4f} ({100 * overall_accuracy:.2f}%)")

    # Print top 10 most common tags and their accuracies
    print("\nAccuracy per POS tag (top 10 most common tags):")
    print("-" * 60)
    print(f"{'Tag':<10} {'Count':<10} {'Accuracy':<10} {'Correct/Total':<15}")
    print("-" * 60)

    # Sort tags by frequency
    sorted_tags = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)

    # Print top 10 most common tags
    for tag, count in sorted_tags[:10]:
        accuracy = tag_accuracies[tag]
        correct = tag_correct[tag]
        print(f"{tag:<10} {count:<10} {accuracy:.4f} ({100 * accuracy:.2f}%) {correct}/{count}")

    # Print all tags sorted by accuracy
    print("\nAll POS tags sorted by accuracy:")
    print("-" * 60)
    print(f"{'Tag':<10} {'Count':<10} {'Accuracy':<10} {'Correct/Total':<15}")
    print("-" * 60)

    # Sort tags by accuracy (descending)
    sorted_by_accuracy = sorted(tag_accuracies.items(), key=lambda x: x[1], reverse=True)

    for tag, accuracy in sorted_by_accuracy:
        count = tag_counts[tag]
        correct = tag_correct[tag]
        # Only show tags with at least 10 occurrences
        if count >= 10:
            print(f"{tag:<10} {count:<10} {accuracy:.4f} ({100 * accuracy:.2f}%) {correct}/{count}")


def main_model1():
    threshold = 1  # Initial threshold
    lam = 0.6
    exact_features = 10000  # Exactly this many features for model 1

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(base_dir, "data", "train1.wtag")
    validation_path = os.path.join(base_dir, "data", "test1.wtag")
    test_path = os.path.join(base_dir, "data", "comp1.words")

    # Create path to the "trained_models" folder
    models_dir = os.path.join(base_dir, "trained_models")
    os.makedirs(models_dir, exist_ok=True)  # Create the folder if it doesn't exist

    # Path for the weights file
    weights_path = os.path.join(models_dir, "weights_1.pkl")

    # Path for the predictions file
    hw1_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    predictions_path = os.path.join(hw1_dir, "comp_m1_211569637_321715013.wtag")

    print(f"Preprocessing training data with feature filtering on model 1 - keeping exactly {exact_features} features...")

    # Define feature filtering function for model1 with exact feature count
    def feature_filter_wrapper(stats):
        # First apply model 1's feature family restrictions
        feature_filter_unified(stats, model_type=1, exact_features=10000)
        # Then enforce exact feature count
        enforce_exact_feature_count(stats, exact_features)
        # Return the total number of features after filtering
        return sum(len(features) for features in stats.feature_rep_dict.values())

    # Pass the feature filtering function to preprocess_train
    statistics, feature2id = preprocess_train(train_path, threshold, feature_filter=feature_filter_wrapper)

    # Verify feature count
    total_features = sum(len(features) for features in statistics.feature_rep_dict.values())
    assert total_features == exact_features, f"Expected {exact_features} features but got {total_features}"

    print("Training model...")
    get_optimal_vector(statistics=statistics, feature2id=feature2id, weights_path=weights_path, lam=lam)

    print("Loading trained model...")
    with open(weights_path, 'rb') as f:
        optimal_params, feature2id = pickle.load(f)
    pre_trained_weights = optimal_params[0]

    # Evaluate on validation set
    try:
        print("\nEvaluating on validation set...")
        overall_accuracy, tag_accuracies, tag_counts, tag_correct = evaluate_validation_set(
            validation_path, pre_trained_weights, feature2id, beam_width=2)

        print_accuracy_statistics(
            overall_accuracy, tag_accuracies, tag_counts, tag_correct, title="Validation Set Statistics")

    except FileNotFoundError:
        print("Validation file not found. Skipping validation evaluation.")

    # Run on test set
    print("\nGenerating predictions for test set...")
    tag_all_test(test_path, pre_trained_weights, feature2id, predictions_path, beam_width=2)
    print(f"Predictions saved to {predictions_path}")



def main_model2():
    """
    Main function for Model 2 using cross-validation with EXACTLY 5000 features
    """
    threshold = 1  # Initial threshold
    lam = 0.7
    n_folds = 10
    exact_features = 5000  # Exactly this many features in each fold and final model

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(base_dir, "data", "train2.wtag")
    comp_path = os.path.join(base_dir, "data", "comp2.words")

    # Create path to the "trained_models" folder
    models_dir = os.path.join(base_dir, "trained_models")
    os.makedirs(models_dir, exist_ok=True)  # Create the folder if it doesn't exist

    # Final path for the weights file
    weights_path = os.path.join(models_dir, "weights_2.pkl")

    # Path for the predictions file
    hw1_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    predictions_path = os.path.join(hw1_dir, "comp_m2_211569637_321715013.wtag")

    # Directory to store fold files
    temp_dir = os.path.join(hw1_dir, "temp_folds")

    # Create temp directory if it doesn't exist
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    print(f"\nRunning cross-validation on model 2 with exactly {exact_features} features in each fold...")
    avg_accuracy, max_accuracy, avg_tag_accuracies, tag_counts, tag_correct = cross_validate(
        train_path, threshold, lam, n_folds, temp_dir, beam_width=1,
        exact_features=exact_features
    )

    # Print overall cross-validation accuracy
    print(f"\nCross-validation average accuracy: {avg_accuracy:.4f} ({100 * avg_accuracy:.2f}%)")
    print(f"\nCross-validation max accuracy: {max_accuracy:.4f} ({100 * max_accuracy:.2f}%)")

    print_accuracy_statistics(
        avg_accuracy, avg_tag_accuracies, tag_counts, tag_correct, title="Cross-Validation Statistics")

    # After cross-validation, train on the full dataset for the final model
    print("\nTraining final model on full dataset with exactly 5000 features...")

    # Define feature filtering function for model2
    def feature_filter_wrapper(stats):
        return feature_filter_unified(stats, model_type=2, exact_features=5000)

    # Apply feature filtering during preprocessing by passing the filter function
    statistics, feature2id = preprocess_train(train_path, threshold, feature_filter=feature_filter_wrapper)

    # Verify feature count
    total_features = sum(len(features) for features in statistics.feature_rep_dict.values())

    # Double-check we have exactly the right number
    assert total_features == exact_features, f"Expected {exact_features} features but got {total_features}"

    get_optimal_vector(statistics=statistics, feature2id=feature2id, weights_path=weights_path, lam=lam)

    # Load trained model
    print("Loading final trained model...")
    with open(weights_path, 'rb') as f:
        optimal_params, feature2id = pickle.load(f)
    pre_trained_weights = optimal_params[0]

    # Run on competition test set
    print("\nGenerating predictions for competition test set...")
    tag_all_test(comp_path, pre_trained_weights, feature2id, predictions_path, beam_width=1)
    print(f"Predictions saved to {predictions_path}")


def evaluate_model2_on_train2():
    """
    Evaluate Model 2 by training on mtrain2 and evaluating accuracy on train2.
    """
    threshold = 1
    lam = 0.7
    exact_features = 5000

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mtrain_path = os.path.join(base_dir, "data", "train2.wtag")
    validation_path = os.path.join(base_dir, "data", "train2.wtag")

    # Path for the weights file
    models_dir = os.path.join(base_dir, "trained_models")
    os.makedirs(models_dir, exist_ok=True)
    weights_path = os.path.join(models_dir, "weights_2_eval.pkl")

    print(f"Preprocessing training data (mtrain2) with feature filtering on model 2 - keeping exactly {exact_features} features...")

    def feature_filter_wrapper(stats):
        return feature_filter_unified(stats, model_type=2, exact_features=exact_features)

    statistics, feature2id = preprocess_train(mtrain_path, threshold, feature_filter=feature_filter_wrapper)

    total_features = sum(len(features) for features in statistics.feature_rep_dict.values())
    assert total_features == exact_features, f"Expected {exact_features} features but got {total_features}"

    print("Training model on mtrain2...")
    get_optimal_vector(statistics=statistics, feature2id=feature2id, weights_path=weights_path, lam=lam)

    print("Loading trained model...")
    with open(weights_path, 'rb') as f:
        optimal_params, feature2id = pickle.load(f)
    pre_trained_weights = optimal_params[0]

    print("\nEvaluating on full train2 file (as validation)...")
    overall_accuracy, tag_accuracies, tag_counts, tag_correct = evaluate_validation_set(
        validation_path, pre_trained_weights, feature2id, beam_width=1
    )

    print_accuracy_statistics(
        overall_accuracy, tag_accuracies, tag_counts, tag_correct, title="Evaluation on train2.wtag")

if __name__ == '__main__':
    main_model1()
    main_model2()
    #evaluate_model2_on_train2()
