import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import time
import queue
import threading
import json
import pandas as pd
from openai import OpenAI
import os
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from datasets import Dataset
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder, TargetEncoder
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. Load the WangchanBERTa model and tokenizer
print("Loading comment embedder model...")
COMMENT_EMBEDDING_MODEL_NAME = "airesearch/wangchanberta-base-att-spm-uncased"
comment_tokenizer = AutoTokenizer.from_pretrained(COMMENT_EMBEDDING_MODEL_NAME)
comment_model = AutoModel.from_pretrained(COMMENT_EMBEDDING_MODEL_NAME)

# Move model to GPU if available for faster processing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
comment_model = comment_model.to(device)
comment_model.eval()  # Set model to evaluation mode

TYPHOON_API_KEY = 'API_KEY_HERE'

SUBTYPE_MODEL_NAME = "airesearch/wangchanberta-base-att-spm-uncased"
SUBTYPE_NUM_LABELS = 6  # Categories 0, 1, 2, 3, 4, 5
SUBTYPE_OUTPUT_DIR = "./wangchanberta-traffy-subtypes"
SUBTYPE_TRAINING_DATA_FNAME = "typhoon_subcategory.csv"
SUBTYPE_MODEL_PATH = "./wangchanberta-traffy-subtypes"

def main():
    if TYPHOON_API_KEY == 'API_KEY_HERE':
        raise NotImplementedError("Please input your typhoon API key.")

    print("Loading df...")
    df = load_df('bangkok_combined_cleaned_with_ticket_id.csv')

    print("Generating train-test split...")
    train_working_on_df, test_working_on_df = train_test_split(df, test_size=0.2, random_state=42)
    train_working_on_df.reset_index(drop=True, inplace=True)
    test_working_on_df.reset_index(drop=True, inplace=True)

    print("Getting comment features...")
    train_working_on_df = get_comment_features(train_working_on_df)
    test_working_on_df = get_comment_features(test_working_on_df)

    print("Initialize Typhoon client...")
    typhoon_client = OpenAI(
        api_key=TYPHOON_API_KEY,
        base_url="https://api.opentyphoon.ai/v1"
    )

    print("Making features...")

    print("Creating subtype data...")
    create_subtype_data(train_working_on_df.sample(2000), typhoon_client)
    
    print("Creating subtype model...")
    create_subtype_model()

    print("Creating subtype features...")
    train_working_on_df = create_subtype_feature(train_working_on_df)
    test_working_on_df = create_subtype_feature(test_working_on_df)

    print("Creating subtype encodings...")
    subtype_encoder = LabelEncoder()
    train_working_on_df['subtype_encoded'] = subtype_encoder.fit_transform(train_working_on_df['predicted_label_string'])
    test_working_on_df['subtype_encoded'] = subtype_encoder.transform(test_working_on_df['predicted_label_string'])

    print("Creating organization features")
    train_working_on_df, test_working_on_df = create_organization_feature(train_working_on_df, test_working_on_df)
    
    print("Creating location features...")
    train_working_on_df, test_working_on_df = create_location_feature(train_working_on_df, test_working_on_df)

    print("Creating quantile labels...")
    train_working_on_df, test_working_on_df = create_quantile_labels(train_working_on_df, test_working_on_df)
    
    print("Creating train-test df with filtered labels...")
    train_df, test_df = create_train_test_df_with_filtered_labels(train_working_on_df, test_working_on_df)

    print("Training model...")
    model = train_model(train_df, test_df)
    
    print("Predicting model with metrics...")
    predict_model_with_metrics(test_df, model)

# Load up df
def load_df(df_path):
    df = pd.read_csv(df_path)

    working_on_type = 'ถนน'
    working_on_df = df[(df['cleaned_type'] == working_on_type)]
    working_on_df.dropna(subset=['photo_after'], inplace=True)
    working_on_df.dropna(subset=['comment'], inplace=True)
    working_on_df.reset_index(drop=True, inplace=True)

    return working_on_df

# Using WongchanBERTa as text embedder
def get_comment_features(df):
    def get_wangchanberta_embeddings(texts, batch_size=32):
        """
        Generates embeddings for a list of Thai text strings.
        """
        all_embeddings = []
        
        # Process in batches to avoid running out of memory
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i:i+batch_size]

            # Tokenize the batch. WangchanBERTa handles space and special characters natively.
            inputs = comment_tokenizer(
                list(batch_texts), 
                padding=True, 
                truncation=True, 
                max_length=128,  # Traffy Fondue comments are usually short; 128 is a safe length
                return_tensors="pt"
            )
            
            # Move inputs to the same device as the model
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = comment_model(**inputs)
                
                # The last hidden state has shape: [batch_size, sequence_length, hidden_dim]
                # (WangchanBERTa's hidden_dim is 768)
                last_hidden_state = outputs.last_hidden_state
                
                # Use 'Mean Pooling' to collapse the sequence length axis into a single vector
                # We filter out padding tokens using the attention mask
                attention_mask = inputs['attention_mask'].unsqueeze(-1)
                token_embeddings = last_hidden_state * attention_mask
                
                sum_embeddings = torch.sum(token_embeddings, dim=1)
                sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
                
                batch_embeddings = sum_embeddings / sum_mask
                all_embeddings.append(batch_embeddings.cpu().numpy())
                
        return np.vstack(all_embeddings)

    # --- Example Usage with Traffy Fondue-style data ---
    comments = df['comment']

    # Generate the 768-dimensional embeddings
    embeddings = get_wangchanberta_embeddings(comments, batch_size=128)

    comment_embeddings_column_names = [f'comment_embedding_{i}' for i in range(embeddings.shape[1])]

    df = pd.concat([df, pd.DataFrame(embeddings.tolist(), columns=comment_embeddings_column_names)], axis=1)

    df['comment_length'] = len(df['comment'])

    return df

def create_subtype_data(train_df, typhoon_client):
    SYSTEM_PROMPT = """You are an expert AI Data Annotator specializing in analyzing Thai urban citizen complaints for the Traffy Fondue platform. Your job is to classify a complaint into an operational index (0-5) that correlates with task resolution time (SLA).

    ### CATEGORIES DEFINITIONS:
    0: Obstruction (Cars blocking alleys, vendors on road, minor local enforcement. SLA: Hours to Days).
    1: Pothole (Minor surface hazards, standard potholes, uneven manholes. SLA: 1-3 Days).
    2: Marking_Sign (Traffic paint, faded lines, missing signs, broken streetlights. SLA: Days to a Week).
    3: Structural_Damage (Deep structural failures, severe road depressions, sunken bridges. SLA: Weeks to Months).
    4: Contractor_Digging (Active utilities digging or MRT contractors leaving road damaged/unfinished. SLA: Unpredictable).
    5: Unknown (Insufficient details or completely irrelevant to roads).

    ### OUTPUT FORMAT:
    You must respond with a strict JSON object containing "reasoning" followed by "category_index". The "category_index" must be an integer between 0 and 5.

    Example Output format:
    {"reasoning": "User complains about street vendors placing tables blocking traffic.", "category_index": 0}"""


    class ResilientTraffyProcessor:
        def __init__(self, requests_per_second=5, requests_per_minute=200):
            self.queue = queue.Queue()
            
            # Calculate the safest delay interval required to satisfy both constraints
            rps_interval = 1.0 / requests_per_second     # 0.20 seconds
            rpm_interval = 60.0 / requests_per_minute   # 0.30 seconds
            self.interval = max(rps_interval, rpm_interval) # Safeguards both simultaneously
            
            self.lock = threading.Lock()
            self.last_request_time = 0
            
            # Thread-safe storage for finalized results
            self.results_lock = threading.Lock()
            self.processed_results = []
            
            # Track total successful rows
            self.success_count = 0

        def add_task(self, comment_id, comment_text, retry_count=0):
            """Adds a task with a retry tracker to handle network failures."""
            self.queue.put((comment_id, comment_text, retry_count))

        def _throttle(self):
            """Thread-safe mechanism to guarantee rate-limit bounds."""
            with self.lock:
                current_time = time.time()
                time_since_last_request = current_time - self.last_request_time

                if time_since_last_request < self.interval:
                    sleep_time = self.interval - time_since_last_request
                    time.sleep(sleep_time)

                self.last_request_time = time.time()

        def _make_request(self, comment_id, comment_text, retry_count):
            # Apply strict API pacing
            self._throttle()

            try:
                response = typhoon_client.chat.completions.create(
                    model="typhoon-v2.5-30b-a3b-instruct",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Complaint text: {comment_text}"}
                    ],
                    temperature=0.1,
                    response_format={"type": "json_object"},
                    timeout=15.0 # Set explicit timeout limits to prevent lingering threads
                )
                
                raw_content = response.choices[0].message.content
                result_json = json.loads(raw_content)
                
                category_id = int(result_json.get("category_index", 5))
                reasoning = result_json.get("reasoning", "")
                
                if category_id not in [0, 1, 2, 3, 4, 5]:
                    category_id = 5

                # Save valid structural outputs securely
                with self.results_lock:
                    self.processed_results.append({
                        "id": comment_id,
                        "comment": comment_text,
                        "predicted_category_index": category_id,
                        "llm_reasoning": reasoning
                    })
                    self.success_count += 1
                    print(f"[SUCCESS] ID {comment_id} finished successfully. Assigned Category {category_id}")

            except Exception as e:
                # Re-queue logic up to 3 times to prevent infinite loops on broken formatting entries
                if retry_count < 3:
                    print(f"[FAILED] ID {comment_id} ran into an error ({str(e)}). Re-queueing... (Attempt {retry_count + 1}/3)")
                    # Brief sleep buffer to prevent instant failure looping during temporary connection drops
                    time.sleep(0.5) 
                    self.add_task(comment_id, comment_text, retry_count + 1)
                else:
                    print(f"[CRITICAL FAILURE] ID {comment_id} failed after 3 attempts. Saving as Category 5 (Unknown).")
                    with self.results_lock:
                        self.processed_results.append({
                            "id": comment_id,
                            "comment": comment_text,
                            "predicted_category_index": 5,
                            "llm_reasoning": f"Failed after 3 retries. Error: {str(e)}"
                        })

        def _worker(self):
            while True:
                try:
                    # Poll items with a short timeout constraint so threads can cleanly shut down when finished
                    comment_id, comment_text, retry_count = self.queue.get(timeout=2)
                    self._make_request(comment_id, comment_text, retry_count)
                    self.queue.task_done()
                except queue.Empty:
                    break

        def run_parallel(self, num_threads=4):
            threads = []
            for _ in range(num_threads):
                t = threading.Thread(target=self._worker)
                t.start()
                threads.append(t)

            self.queue.join()
            return self.processed_results
        
    processor = ResilientTraffyProcessor(requests_per_second=5, requests_per_minute=200)

    train_df = train_df.sample(2000)

    for i, row in train_df.iterrows():
        processor.add_task(i, row["comment"])

    print(f"Executing robust data segmentation across {train_df.shape[0]} rows...\n")

    start_time = time.time()
    final_output = processor.run_parallel(num_threads=4)
    end_time = time.time()

    output_df = pd.DataFrame(final_output)
    print("\n--- Pipeline Execution Report ---")
    print(f"Total Completed: {processor.success_count}/{train_df.shape[0]} rows")
    print(f"Total Performance Duration: {end_time - start_time:.2f} seconds")

    train_df['id'] = train_df.index
    output_df.index = output_df['id']

    train_df = pd.concat([train_df, output_df], axis=1)
    train_df = train_df.loc[:,~train_df.columns.duplicated()].copy()
    train_df.to_csv(SUBTYPE_TRAINING_DATA_FNAME , index=True)

def create_subtype_model():
    if os.path.exists(SUBTYPE_TRAINING_DATA_FNAME):
        df = pd.read_csv(SUBTYPE_TRAINING_DATA_FNAME)
    else:
        raise NotImplementedError("Go make the subcategory data from typhoon API.")

    # Rename columns to match Hugging Face expectations
    df = df.rename(columns={"comment": "text", "predicted_category_index": "label"})

    # Ensure data types are correct
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)

    # Split into Train (80%) and Validation (20%) sets
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

    # Convert Pandas DataFrames to Hugging Face Dataset objects
    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))

    # ==========================================
    # 🔤 TOKENIZATION
    # ==========================================

    # WangchanBERTa requires a specific tokenizer engine
    tokenizer = AutoTokenizer.from_pretrained(SUBTYPE_MODEL_NAME)

    def tokenize_function(examples):
        # Truncate to 250 tokens since Traffy Fondue text is mostly short/medium text
        return tokenizer(examples["text"], truncation=True, max_length=250)

    # Apply tokenization in parallel batches
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_val = val_dataset.map(tokenize_function, batched=True)

    # Dynamically pad batches during training to minimize memory usage
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # ==========================================
    # 📊 METRICS & MODEL EVALUATION
    # ==========================================

    def compute_metrics(eval_pred):
        """Calculates accuracy and macro F1-score for evaluation logs."""
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        
        # Calculate performance matrices
        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='macro')
        acc = accuracy_score(labels, predictions)
        
        return {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }

    # Load the core Pre-trained WangchanBERTa sequence classification architecture
    model = AutoModelForSequenceClassification.from_pretrained(
        SUBTYPE_MODEL_NAME, 
        num_labels=SUBTYPE_NUM_LABELS
    ).to(device)

    # ==========================================
    # 🚀 TRAINING CONFIGURATIONS & LOOP
    # ==========================================

    training_args = TrainingArguments(
        output_dir=SUBTYPE_OUTPUT_DIR,
        learning_rate=2e-5,               # Ideal learning rate range for Fine-tuning Transformers
        per_device_train_batch_size=16,    # Adjust based on your GPU VRAM (Decrease to 8 if Out Of Memory occurs)
        per_device_eval_batch_size=16,
        num_train_epochs=8,               # 3-5 epochs is typical to prevent overfitting on small seed sets
        weight_decay=0.01,
        eval_strategy="epoch",      # Evaluate loss/metrics at the end of every epoch
        save_strategy="epoch",            # Save checkpoints sequentially
        load_best_model_at_end=True,       # Load the weights that achieved the highest metric at completion
        metric_for_best_model="f1",        # Rely on Macro-F1 because class distributions might be imbalanced
        logging_steps=10,                  # Print logs frequently 
        report_to="none"                  # Set to "wandb" if you track experiments via Weights & Biases
    )

    #  Fixed for Transformers 5.x
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=tokenizer,  # <--- RENAME TO THIS
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Begin execution
    print("Starting Model Fine-Tuning...")
    trainer.train()

    # Save the finalized pipeline weights locally
    print(f"Training Complete! Saving best weights to {SUBTYPE_OUTPUT_DIR}")
    trainer.save_model(SUBTYPE_OUTPUT_DIR)
    tokenizer.save_pretrained(SUBTYPE_OUTPUT_DIR)

def create_subtype_feature(input_df):
    model = AutoModelForSequenceClassification.from_pretrained(
        SUBTYPE_MODEL_NAME, 
        num_labels=SUBTYPE_NUM_LABELS
    ).to(device)

    df = input_df[['comment']]

    # Convert our Pandas DataFrame into a native Hugging Face Dataset
    raw_dataset = Dataset.from_pandas(df.reset_index(drop=True))

    # --- 3. High-Performance Tokenization ---
    tokenizer = AutoTokenizer.from_pretrained(SUBTYPE_MODEL_PATH)

    def preprocess_function(examples):
        """Tokenize the text on the CPU before passing to DataLoader."""
        return tokenizer(
            examples["comment"], 
            truncation=True, 
            padding=True,
            max_length=250  # Hard boundary truncation shields your GPU from crashes
        )

    print("Mapping tokenization across dataset...")
    # batched=True processes texts concurrently; remove_columns drops raw text to save RAM
    tokenized_dataset = raw_dataset.map(preprocess_function, batched=True, remove_columns=["comment"])

    # Set format to return PyTorch tensors directly
    tokenized_dataset.set_format("torch")

    # --- 4. Instantiate PyTorch DataLoader ---
    # DataCollatorWithPadding dynamically pads sequences within individual batches
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    BATCH_SIZE = 16
    dataloader = DataLoader(
        tokenized_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        collate_fn=data_collator
    )

    # --- 5. Initialize Model Head ---
    id2label = {0: "Obstruction", 1: "Pothole", 2: "Marking_Sign", 3: "Structural_Damage", 4: "Contractor_Digging", 5: "Unknown"}
    label2id = {v: k for k, v in id2label.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        SUBTYPE_MODEL_PATH, 
        num_labels=6, 
        id2label=id2label, 
        label2id=label2id
    ).to(device)

    model.eval()  # Set model to evaluation mode (freezes dropout/batchnorm weights)

    # --- 6. Execution Loop with Visual Tracking ---
    predicted_indices = []
    confidence_scores = []

    print(f"Beginning batched stream inference across {len(dataloader)} steps...")
    with torch.no_grad():  # Disables gradient calculation to save massive VRAM and accelerate calculation
        for batch in tqdm(dataloader, desc="Inference Progress"):
            # Stream the mini-batch to your GPU
            inputs = {k: v.to(device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model(**inputs)
            
            # Calculate probabilities and extract labels
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            
            preds = torch.argmax(probabilities, dim=-1).cpu().tolist()
            scores = torch.max(probabilities, dim=-1).values.cpu().tolist()
            
            predicted_indices.extend(preds)
            confidence_scores.extend(scores)

    # --- 7. Append Results Back into the Master DataFrame ---
    df["predicted_category_index"] = predicted_indices
    df["predicted_label_string"] = df["predicted_category_index"].map(id2label)
    df["model_confidence"] = confidence_scores

    return pd.concat([input_df, df], axis=1)

def create_organization_feature(train_working_on_df, test_working_on_df):
    def extract_organization(org_name):
        org_array = org_name.split(", ")
        
        return len(org_array)

    def extract_organization_for_test(org_name):
        org_array = org_name.split(", ")
        
        return org_array[0]

    train_working_on_df['initial_organization_name'] = train_working_on_df['organization_action'].apply(extract_organization_for_test)
    test_working_on_df['initial_organization_name'] = test_working_on_df['organization_action'].apply(extract_organization_for_test)

    initial_org_name_encoder = LabelEncoder()
    train_working_on_df['initial_organization_label'] = initial_org_name_encoder.fit_transform(train_working_on_df['initial_organization_name'])

    test_working_on_df['initial_organization_name'] = test_working_on_df['initial_organization_name'].map(lambda s: '<unknown>' if s not in initial_org_name_encoder.classes_ else s)
    initial_org_name_encoder.classes_ = np.append(initial_org_name_encoder.classes_, '<unknown>')
    test_working_on_df['initial_organization_label'] = initial_org_name_encoder.transform(test_working_on_df['initial_organization_name'])

    train_working_on_df['final_organization_name'] = train_working_on_df['organization_action'].apply(extract_organization_for_test)
    test_working_on_df['final_organization_name'] = test_working_on_df['organization_action'].apply(extract_organization_for_test)

    final_org_name_encoder = LabelEncoder()
    train_working_on_df['final_organization_label'] = final_org_name_encoder.fit_transform(train_working_on_df['final_organization_name'])

    test_working_on_df['final_organization_name'] = test_working_on_df['final_organization_name'].map(lambda s: '<unknown>' if s not in final_org_name_encoder.classes_ else s)
    final_org_name_encoder.classes_ = np.append(final_org_name_encoder.classes_, '<unknown>')
    test_working_on_df['final_organization_label'] = final_org_name_encoder.transform(test_working_on_df['final_organization_name'])

    def extract_organization(org_name):
        org_array = org_name.split(", ")
        
        return len(org_array)

    train_working_on_df['number_of_organizations'] = train_working_on_df['organization'].apply(extract_organization)
    train_working_on_df['number_of_organization_actions'] = train_working_on_df['organization_action'].apply(extract_organization)

    test_working_on_df['number_of_organizations'] = test_working_on_df['organization'].apply(extract_organization)
    test_working_on_df['number_of_organization_actions'] = test_working_on_df['organization_action'].apply(extract_organization)

    mean_num_of_actions_dict = train_working_on_df.groupby('initial_organization_name').mean(numeric_only=True)['number_of_organization_actions'].to_dict()

    train_working_on_df['mean_number_of_referrals'] = train_working_on_df['initial_organization_name'].apply(lambda x: mean_num_of_actions_dict.get(x, -1))
    test_working_on_df['mean_number_of_referrals'] = test_working_on_df['initial_organization_name'].apply(lambda x: mean_num_of_actions_dict.get(x, -1))

    return train_working_on_df, test_working_on_df

def create_location_feature(train_working_on_df, test_working_on_df):
    district_encoder = TargetEncoder(target_type='continuous')
    train_working_on_df['district_encoded'] = district_encoder.fit_transform(train_working_on_df['district'].to_numpy().reshape(-1, 1), train_working_on_df['duration_days_total'])
    test_working_on_df['district_encoded'] = district_encoder.transform(test_working_on_df['district'].to_numpy().reshape(-1, 1))

    subdistrict_encoder = TargetEncoder(target_type='continuous')
    train_working_on_df['subdistrict_encoded'] = subdistrict_encoder.fit_transform(train_working_on_df['subdistrict'].to_numpy().reshape(-1, 1), train_working_on_df['duration_days_total'])
    test_working_on_df['subdistrict_encoded'] = subdistrict_encoder.transform(test_working_on_df['subdistrict'].to_numpy().reshape(-1, 1))

    return train_working_on_df, test_working_on_df

def create_quantile_labels(train_working_on_df, test_working_on_df):
    first_quantile = train_working_on_df['duration_days_total'].quantile(0.33)
    second_quantile = train_working_on_df['duration_days_total'].quantile(0.66)

    train_working_on_df.loc[train_working_on_df[train_working_on_df['duration_days_total'] <= first_quantile].index, 'bucket'] = '0-33%'
    train_working_on_df.loc[train_working_on_df[(train_working_on_df['duration_days_total'] > first_quantile) & (train_working_on_df['duration_days_total'] <= second_quantile)].index, 'bucket'] = '33-66%'
    train_working_on_df.loc[train_working_on_df[train_working_on_df['duration_days_total'] > second_quantile].index, 'bucket'] = '66-100%'

    test_working_on_df.loc[test_working_on_df[test_working_on_df['duration_days_total'] <= first_quantile].index, 'bucket'] = '0-33%'
    test_working_on_df.loc[test_working_on_df[(test_working_on_df['duration_days_total'] > first_quantile) & (test_working_on_df['duration_days_total'] <= second_quantile)].index, 'bucket'] = '33-66%'
    test_working_on_df.loc[test_working_on_df[test_working_on_df['duration_days_total'] > second_quantile].index, 'bucket'] = '66-100%'

    return train_working_on_df, test_working_on_df

def create_train_test_df_with_filtered_labels(train_working_on_df, test_working_on_df):
    encoded_features = [
        "district_encoded",
        "subdistrict_encoded",
        "initial_organization_label",
        "number_of_organizations",
        "mean_number_of_referrals",
        "comment_length",
    ]
    features_to_engineer = ["subtype_encoded", "model_confidence"]

    comment_embeddings_column_names = [f"comment_embedding_{i}" for i in range(768)]

    train_df = train_working_on_df[
        comment_embeddings_column_names
        + ["bucket"]
        + encoded_features
        + features_to_engineer
    ]
    train_df = train_df.sample(frac=1).reset_index(drop=True)

    test_df = test_working_on_df[
        comment_embeddings_column_names
        + ["bucket"]
        + encoded_features
        + features_to_engineer
    ]

    return train_df, test_df

def train_model(train_df, test_df):
    model = CatBoostClassifier(random_state=42, task_type="GPU")

    model.fit(train_df.drop(columns=['bucket']), train_df['bucket'], eval_set=(test_df.drop(columns=['bucket']), test_df['bucket']), verbose=10)

    return model

def predict_model_with_metrics(test_df, model):
    bucket_labels = model.predict(test_df.drop(columns=['bucket']))

    print(classification_report(test_df['bucket'], bucket_labels))
    print("Accuracy:", accuracy_score(test_df['bucket'], bucket_labels))

    conf_matrix = confusion_matrix(test_df['bucket'], bucket_labels)

    # Plot the confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['0-33%', '33-66%', '66-100%'], yticklabels=['0-33%', '33-66%', '66-100%'])
    plt.xlabel('Predicted Bucket')
    plt.ylabel('True Bucket')
    plt.title('Confusion Matrix for Random Forest Classifier')
    plt.show()

if __name__ == '__main__':
    main()