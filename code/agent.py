import os
import json
from typing import Dict, List, Tuple
try:
    import openai
except ImportError:
    openai = None
try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None
from dotenv import load_dotenv

load_dotenv()

class SupportAgent:
    def __init__(self, retriever):
        self.retriever = retriever
        
        # Initialize LLM clients
        self.openai_client = None
        self.anthropic_client = None
        
        if os.getenv("OPENAI_API_KEY"):
            self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        if os.getenv("ANTHROPIC_API_KEY"):
            self.anthropic_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        
        # Use OpenAI by default, fallback to Anthropic, then to simple rules
        self.primary_client = self.openai_client or self.anthropic_client
    
    def classify_ticket(self, issue: str, subject: str, company: str) -> Dict:
        """Classify the ticket and decide on action"""
        
        if not self.primary_client:
            return self._rule_based_classification(issue, subject, company)
        
        # Retrieve relevant documents
        retrieved_docs = self.retriever.retrieve(f"{subject} {issue}", company, top_k=3)
        
        # Prepare context from retrieved docs
        context = ""
        for i, doc_info in enumerate(retrieved_docs):
            doc = doc_info['document']
            content = doc_info['content']
            context += f"Document {i+1} ({doc['company']} - {doc['title']}):\n{content}\n\n"
        
        # Create prompt for classification
        prompt = f"""Analyze this support ticket and provide a structured response.

Ticket Details:
- Issue: {issue}
- Subject: {subject}
- Company: {company}

Retrieved Support Documents:
{context}

Based on the ticket and support documents, classify and respond:

1. Request Type: Choose from [product_issue, feature_request, bug, invalid]
2. Product Area: The most relevant support category/domain area
3. Status: Choose [replied, escalated] - escalate for high-risk, sensitive, or unsupported cases
4. Response: If status is 'replied', provide a helpful user-facing answer grounded in the support documents. If 'escalated', provide a brief message explaining why.
5. Justification: Concise explanation of your decision

High-risk cases that require escalation:
- Account security/access issues
- Billing/payment problems
- Legal/privacy concerns
- Sensitive personal data
- Cases not covered in the provided corpus
- Malicious or inappropriate content

Output as JSON with keys: request_type, product_area, status, response, justification"""

        # Get LLM response
        response = self._call_llm(prompt)
        
        try:
            result = json.loads(response)
            return result
        except:
            # Fallback parsing
            return self._parse_response(response)
    
    def _rule_based_classification(self, issue: str, subject: str, company: str) -> Dict:
        """Simple rule-based classification when no LLM available"""
        text = f"{subject} {issue}".lower()
        
        # Retrieve relevant documents
        retrieved_docs = self.retriever.retrieve(text, company, top_k=3)
        
        # Check for escalation triggers
        escalation_keywords = [
            'password', 'security', 'billing', 'payment', 'credit card', 'account access',
            'delete account', 'privacy', 'legal', 'fraud', 'hack', 'breach', 'lost access'
        ]
        
        if any(keyword in text for keyword in escalation_keywords):
            return {
                'request_type': 'product_issue',
                'product_area': 'Account Security' if 'account' in text or 'password' in text else 'General',
                'status': 'escalated',
                'response': 'This appears to be a sensitive issue that requires human review. Please contact support directly.',
                'justification': 'Contains sensitive keywords requiring escalation.'
            }
        
        # Check for bug reports
        bug_keywords = ['bug', 'error', 'not working', 'broken', 'crash', 'fail', 'issue']
        if any(keyword in text for keyword in bug_keywords):
            return {
                'request_type': 'bug',
                'product_area': 'Technical Support',
                'status': 'replied',
                'response': 'Thank you for reporting this issue. Our technical team will investigate and provide an update soon.',
                'justification': 'Appears to be a technical bug report.'
            }
        
        # Check for feature requests
        feature_keywords = ['feature', 'add', 'new', 'suggest', 'would like', 'request']
        if any(keyword in text for keyword in feature_keywords):
            return {
                'request_type': 'feature_request',
                'product_area': 'Product Development',
                'status': 'replied',
                'response': 'Thank you for your feature suggestion. We appreciate your feedback and will consider it for future updates.',
                'justification': 'Appears to be a feature request.'
            }
        
        # Try to extract product area from retrieved docs
        product_area = 'General Support'
        if retrieved_docs:
            doc = retrieved_docs[0]['document']
            # Try to infer product area from file path or title
            path_parts = doc['file'].split('/')
            if len(path_parts) > 1:
                category = path_parts[-2]  # Parent directory
                product_area = category.replace('-', ' ').replace('_', ' ').title()
        
        # Default response
        return {
            'request_type': 'product_issue',
            'product_area': product_area,
            'status': 'replied',
            'response': 'Thank you for your inquiry. Our support team will assist you with this matter.',
            'justification': 'General inquiry handled by standard support process.'
        }
    
    def _call_llm(self, prompt: str) -> str:
        """Call the primary LLM"""
        if self.openai_client:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1000
            )
            return response.choices[0].message.content
        elif self.anthropic_client:
            response = self.anthropic_client.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=1000,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
        else:
            raise ValueError("No LLM client available")
    
    def _parse_response(self, response: str) -> Dict:
        """Fallback parsing if JSON fails"""
        # Simple extraction - this is a basic fallback
        lines = response.split('\n')
        result = {
            'request_type': 'product_issue',
            'product_area': 'General',
            'status': 'escalated',
            'response': 'Please contact support for assistance.',
            'justification': 'Unable to determine from available information.'
        }
        
        for line in lines:
            if 'Request Type:' in line:
                result['request_type'] = line.split(':', 1)[1].strip().lower()
            elif 'Product Area:' in line:
                result['product_area'] = line.split(':', 1)[1].strip()
            elif 'Status:' in line:
                result['status'] = line.split(':', 1)[1].strip().lower()
            elif 'Response:' in line:
                result['response'] = line.split(':', 1)[1].strip()
            elif 'Justification:' in line:
                result['justification'] = line.split(':', 1)[1].strip()
        
        return result