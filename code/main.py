#!/usr/bin/env python3
"""
Support Triage Agent for HackerRank Orchestrate Hackathon
"""

import os
import sys
import pandas as pd
from retriever import CorpusRetriever
from agent import SupportAgent
import time

def main():
    print("Initializing Support Triage Agent...")
    
    # Initialize retriever
    retriever = CorpusRetriever()
    print(f"Loaded {len(retriever.documents)} documents from corpus")
    
    # Initialize agent
    agent = SupportAgent(retriever)
    
    # Load input CSV
    input_file = os.path.join("..", "support_tickets", "support_tickets.csv")
    output_file = os.path.join("..", "support_tickets", "output.csv")
    
    if not os.path.exists(input_file):
        print(f"Error: Input file {input_file} not found")
        sys.exit(1)
    
    print(f"Loading tickets from {input_file}")
    df = pd.read_csv(input_file)
    
    results = []
    
    print(f"Processing {len(df)} tickets...")
    
    for idx, row in df.iterrows():
        print(f"Processing ticket {idx+1}/{len(df)}")
        
        issue = str(row['Issue']).strip()
        subject = str(row['Subject']).strip() if pd.notna(row['Subject']) else ""
        company = str(row['Company']).strip() if pd.notna(row['Company']) else "None"
        
        # Classify and respond
        try:
            result = agent.classify_ticket(issue, subject, company)
            
            results.append({
                'status': result.get('status', 'escalated'),
                'product_area': result.get('product_area', 'General'),
                'response': result.get('response', 'Please contact support.'),
                'justification': result.get('justification', 'Automated classification.'),
                'request_type': result.get('request_type', 'product_issue')
            })
            
        except Exception as e:
            print(f"Error processing ticket {idx+1}: {e}")
            results.append({
                'status': 'escalated',
                'product_area': 'General',
                'response': 'An error occurred processing your request. Please contact support.',
                'justification': f'Processing error: {str(e)}',
                'request_type': 'invalid'
            })
        
        # Small delay to avoid rate limits
        # time.sleep(0.5)
    
    # Save results
    output_df = pd.DataFrame(results)
    output_df.to_csv(output_file, index=False)
    
    print(f"Results saved to {output_file}")
    print("Processing complete!")

if __name__ == "__main__":
    main()