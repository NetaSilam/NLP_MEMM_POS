import os
import pickle
from inference import tag_all_test


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
MODELS_DIR = os.path.join(PARENT_DIR, "trained_models")
DATA_DIR = os.path.join(PARENT_DIR, "data") 

# model 1 inference
model1_weights_path = os.path.join(MODELS_DIR, "weights_1.pkl")
comp1_words_path = os.path.join(DATA_DIR, "comp1.words")
comp1_output_path = os.path.join(PARENT_DIR, "comp_m1_211569637_321715013.wtag")

print("\nLoading Model 1 weights...")
with open(model1_weights_path, "rb") as f:
    model1_params, model1_feature2id = pickle.load(f)
model1_weights = model1_params[0]

print("Tagging comp1.words using Model 1...")
tag_all_test(comp1_words_path, model1_weights, model1_feature2id, comp1_output_path, beam_width=2)
print(f"Output saved to: {comp1_output_path}")

# model 2 inference
model2_weights_path = os.path.join(MODELS_DIR, "weights_2.pkl")
comp2_words_path = os.path.join(DATA_DIR, "comp2.words")
comp2_output_path = os.path.join(PARENT_DIR, "comp_m2_211569637_321715013.wtag")

print("\nLoading Model 2 weights...")
with open(model2_weights_path, "rb") as f:
    model2_params, model2_feature2id = pickle.load(f)
model2_weights = model2_params[0]

print("Tagging comp2.words using Model 2...")
tag_all_test(comp2_words_path, model2_weights, model2_feature2id, comp2_output_path, beam_width=1)
print(f"Output saved to: {comp2_output_path}")
