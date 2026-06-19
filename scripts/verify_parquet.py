"""
Verify parquet data compatibility with Qwen3.5 tokenizer.

The minimind-o parquet files store raw text strings in 'conversations' column.
Tokenization happens at runtime in OmniDataset.__getitem__, so no pre-migration
is needed. This script simply verifies the data loads correctly.
"""

import argparse
import json
import pyarrow.parquet as pq

try:
    from transformers import AutoTokenizer
except ImportError:
    print("Install transformers to use this script: pip install transformers")
    exit(1)


def verify_parquet(data_path, qwen_model='Qwen/Qwen3.5-0.8B'):
    """Verify parquet data is compatible with Qwen3.5 tokenizer."""
    print(f"Loading parquet: {data_path}")
    table = pq.read_table(data_path)
    print(f"  Rows: {len(table)}")
    print(f"  Columns: {list(table.column_names)}")
    
    # Check required columns
    required = ['conversations']
    optional = ['question_audios', 'answer_audios', 'image_bytes', 'spk_emb']
    
    for col in required:
        if col not in table.column_names:
            print(f"  ERROR: Missing required column: {col}")
            return False
        print(f"  OK: {col}")
    
    for col in optional:
        if col in table.column_names:
            print(f"  OK: {col} (optional)")
    
    # Load tokenizer and verify it can tokenize sample text
    print(f"\nLoading Qwen3.5 tokenizer from: {qwen_model}")
    tokenizer = AutoTokenizer.from_pretrained(qwen_model, trust_remote_code=True)
    print(f"  Vocab size: {tokenizer.vocab_size}")
    
    # Sample a few conversations and verify tokenization
    print("\nVerifying tokenization of sample conversations:")
    for i in range(min(3, len(table))):
        conv_str = table['conversations'][i].as_py()
        conv = json.loads(conv_str)
        texts = [turn.get('content', '') for turn in conv if 'content' in turn]
        for text in texts[:2]:  # Only check first 2 texts per sample
            if len(text) > 5:  # Skip very short texts
                encoded = tokenizer(text, return_tensors='pt')
                n_tokens = len(encoded.input_ids[0])
                decoded = tokenizer.decode(encoded.input_ids[0], skip_special_tokens=True)
                if len(decoded) > 3:  # Only show non-trivial results
                    print(f"  Sample {i}: {n_tokens} tokens, preview: {decoded[:50]}...")
    
    print("\nAll checks passed! Data is compatible with Qwen3.5 tokenizer.")
    return True


def main():
    parser = argparse.ArgumentParser(description='Verify parquet compatibility with Qwen3.5 tokenizer')
    parser.add_argument('--data_path', default='../dataset/sft_t2a_mini.parquet',
                        help='Path to parquet file')
    parser.add_argument('--qwen_model', default='Qwen/Qwen3.5-0.8B',
                        help='Qwen model HF ID or path')
    args = parser.parse_args()
    
    import os
    if not os.path.exists(args.data_path):
        print(f"Error: {args.data_path} not found")
        return
    
    verify_parquet(args.data_path, args.qwen_model)


if __name__ == '__main__':
    main()
