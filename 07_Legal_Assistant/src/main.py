"""
Voice-Activated Legal Assistant
NLP-based contract analysis, legal research automation, and compliance checking
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LegalDocument:
    doc_id: str
    title: str
    doc_type: str  # contract, agreement, policy, regulation
    content: str
    clauses: List[str]
    jurisdiction: str
    date_created: datetime


@dataclass
class ComplianceRule:
    rule_id: str
    jurisdiction: str
    category: str
    description: str
    severity: str  # critical, high, medium, low


class LegalBERTEncoder(nn.Module):
    """BERT-based legal text encoder"""
    
    def __init__(self, model_name: str = 'bert-base-uncased'):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.projection = nn.Linear(768, 512)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.projection(cls_output)


class ClauseClassifier(nn.Module):
    """Classify legal clauses"""
    
    def __init__(self, input_dim: int = 512, num_classes: int = 20):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class RiskAssessor(nn.Module):
    """Assess legal risk in documents"""
    
    def __init__(self, input_dim: int = 512):
        super().__init__()
        self.risk_net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 5),  # Very Low, Low, Medium, High, Critical
            nn.Softmax(dim=-1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.risk_net(x)


class ContractAnalyzer:
    """Analyze contracts for key terms and risks"""
    
    def __init__(self):
        self.key_sections = [
            'termination', 'liability', 'indemnification', 'confidentiality',
            'payment terms', 'dispute resolution', 'warranties', 'intellectual property'
        ]
        
    def extract_clauses(self, document: str) -> List[Dict]:
        """Extract important clauses"""
        # Simplified clause extraction
        sentences = document.split('. ')
        clauses = []
        
        for section in self.key_sections:
            relevant_sentences = [
                s for s in sentences
                if section.lower() in s.lower()
            ]
            
            if relevant_sentences:
                clauses.append({
                    'type': section,
                    'content': '. '.join(relevant_sentences[:2]),
                    'importance': 'high'
                })
        
        return clauses
    
    def identify_obligations(self, document: str) -> List[Dict]:
        """Identify contractual obligations"""
        obligation_keywords = ['shall', 'must', 'will', 'required to', 'obligated']
        sentences = document.split('. ')
        
        obligations = []
        for sentence in sentences:
            if any(keyword in sentence.lower() for keyword in obligation_keywords):
                obligations.append({
                    'text': sentence,
                    'party': 'to be determined',
                    'type': 'obligation'
                })
        
        return obligations
    
    def check_missing_clauses(self, document: str) -> List[str]:
        """Check for missing standard clauses"""
        missing = []
        
        for section in self.key_sections:
            if section.lower() not in document.lower():
                missing.append(section)
        
        return missing


class ComplianceChecker:
    """Check compliance with regulations"""
    
    def __init__(self):
        self.rules = []
        
    def add_rule(self, rule: ComplianceRule):
        """Add compliance rule"""
        self.rules.append(rule)
    
    def check_compliance(self, document: LegalDocument) -> List[Dict]:
        """Check document against compliance rules"""
        violations = []
        
        for rule in self.rules:
            # Check jurisdiction match
            if rule.jurisdiction != 'all' and rule.jurisdiction != document.jurisdiction:
                continue
            
            # Simplified compliance check
            if self._violates_rule(document.content, rule):
                violations.append({
                    'rule_id': rule.rule_id,
                    'severity': rule.severity,
                    'description': rule.description,
                    'category': rule.category
                })
        
        return violations
    
    def _violates_rule(self, content: str, rule: ComplianceRule) -> bool:
        """Check if content violates rule"""
        # Simplified rule checking logic
        rule_keywords = rule.description.lower().split()
        content_lower = content.lower()
        
        # If rule requires certain terms and they're missing
        if 'required' in rule.description.lower():
            return not any(keyword in content_lower for keyword in rule_keywords[:3])
        
        # Random simulation for demo
        return np.random.random() < 0.1


class LegalResearchEngine:
    """Search and retrieve relevant legal precedents"""
    
    def __init__(self):
        self.case_database = []
        self.statute_database = []
        
    def search_precedents(self, query: str, jurisdiction: str, limit: int = 5) -> List[Dict]:
        """Search for relevant legal precedents"""
        # Simulated legal research
        results = [
            {
                'case_name': 'Smith v. Johnson',
                'year': 2020,
                'court': 'Supreme Court',
                'relevance': 0.92,
                'summary': 'Landmark case regarding contract interpretation...',
                'key_holding': 'Parties must act in good faith...'
            },
            {
                'case_name': 'Tech Corp v. Startup Inc',
                'year': 2019,
                'court': 'Appeals Court',
                'relevance': 0.87,
                'summary': 'Intellectual property rights in software...',
                'key_holding': 'Source code is protected under copyright...'
            }
        ]
        
        return results[:limit]
    
    def search_statutes(self, topic: str, jurisdiction: str) -> List[Dict]:
        """Search for relevant statutes"""
        return [
            {
                'statute': 'Commercial Code §2-315',
                'title': 'Implied Warranty of Fitness',
                'jurisdiction': jurisdiction,
                'summary': 'When seller has reason to know...'
            }
        ]


class VoiceLegalAssistant:
    """Main voice-activated legal assistant system"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logger.info(f"Initializing Voice Legal Assistant on {device}")
        
        # Initialize models
        try:
            self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
            self.encoder = LegalBERTEncoder().to(device)
            self.clause_classifier = ClauseClassifier().to(device)
            self.risk_assessor = RiskAssessor().to(device)
        except:
            logger.warning("Could not load transformers models. Using mock implementations.")
            self.tokenizer = None
            self.encoder = None
            self.clause_classifier = None
            self.risk_assessor = None
        
        # Analysis tools
        self.contract_analyzer = ContractAnalyzer()
        self.compliance_checker = ComplianceChecker()
        self.research_engine = LegalResearchEngine()
        
        # Initialize compliance rules
        self._initialize_compliance_rules()
        
    def _initialize_compliance_rules(self):
        """Initialize standard compliance rules"""
        rules = [
            ComplianceRule("R001", "US", "contract", 
                         "Required: Force majeure clause", "medium"),
            ComplianceRule("R002", "US", "contract",
                         "Required: Dispute resolution mechanism", "high"),
            ComplianceRule("R003", "all", "privacy",
                         "Required: Data protection provisions", "critical"),
        ]
        
        for rule in rules:
            self.compliance_checker.add_rule(rule)
    
    def analyze_document(self, document: LegalDocument) -> Dict:
        """Complete document analysis"""
        logger.info(f"Analyzing document: {document.title}")
        
        # Extract clauses
        clauses = self.contract_analyzer.extract_clauses(document.content)
        
        # Identify obligations
        obligations = self.contract_analyzer.identify_obligations(document.content)
        
        # Check missing clauses
        missing_clauses = self.contract_analyzer.check_missing_clauses(document.content)
        
        # Compliance check
        violations = self.compliance_checker.check_compliance(document)
        
        # Risk assessment (simulated)
        risk_score = len(violations) * 0.2 + len(missing_clauses) * 0.1
        risk_level = 'Critical' if risk_score > 0.7 else 'High' if risk_score > 0.4 else 'Medium' if risk_score > 0.2 else 'Low'
        
        return {
            'document_id': document.doc_id,
            'title': document.title,
            'analysis_timestamp': datetime.now(),
            'clauses_identified': clauses,
            'obligations': obligations,
            'missing_clauses': missing_clauses,
            'compliance_violations': violations,
            'risk_assessment': {
                'overall_risk': risk_level,
                'risk_score': min(risk_score, 1.0),
                'risk_factors': {
                    'compliance_issues': len(violations),
                    'missing_standard_clauses': len(missing_clauses),
                    'ambiguous_terms': np.random.randint(0, 5)
                }
            },
            'recommendations': self._generate_recommendations(violations, missing_clauses)
        }
    
    def research_topic(self, topic: str, jurisdiction: str = 'US') -> Dict:
        """Research legal topic"""
        logger.info(f"Researching: {topic}")
        
        precedents = self.research_engine.search_precedents(topic, jurisdiction)
        statutes = self.research_engine.search_statutes(topic, jurisdiction)
        
        return {
            'topic': topic,
            'jurisdiction': jurisdiction,
            'precedents': precedents,
            'statutes': statutes,
            'research_date': datetime.now()
        }
    
    def _generate_recommendations(self, violations: List[Dict], missing_clauses: List[str]) -> List[str]:
        """Generate recommendations"""
        recommendations = []
        
        if violations:
            recommendations.append(f"Address {len(violations)} compliance violation(s)")
            
        if missing_clauses:
            recommendations.append(f"Add missing clauses: {', '.join(missing_clauses[:3])}")
        
        recommendations.append("Review with legal counsel before execution")
        
        return recommendations
    
    def process_voice_query(self, query: str) -> Dict:
        """Process voice query"""
        query_lower = query.lower()
        
        if 'analyze' in query_lower or 'review' in query_lower:
            return {'action': 'document_analysis', 'response': 'I can analyze your document. Please provide the document.'}
        elif 'research' in query_lower or 'precedent' in query_lower:
            return {'action': 'legal_research', 'response': 'I can research legal precedents. What topic would you like to explore?'}
        elif 'compliance' in query_lower:
            return {'action': 'compliance_check', 'response': 'I can check compliance requirements. Which jurisdiction?'}
        else:
            return {'action': 'general', 'response': 'I can help with document analysis, legal research, and compliance checking.'}


def main():
    """Main execution"""
    # Initialize assistant
    assistant = VoiceLegalAssistant()
    
    # Create sample document
    sample_contract = """
    This Agreement is entered into as of January 1, 2024, between Company A and Company B.
    
    1. Payment Terms: The Client shall pay $10,000 upon execution of this agreement.
    
    2. Confidentiality: Both parties shall maintain confidentiality of proprietary information.
    
    3. Termination: Either party may terminate this agreement with 30 days written notice.
    
    4. Intellectual Property: All work product shall be owned by the Client.
    
    5. Warranties: The Service Provider warrants that services will be performed professionally.
    
    The parties agree to the terms set forth above.
    """
    
    document = LegalDocument(
        doc_id="DOC001",
        title="Service Agreement",
        doc_type="contract",
        content=sample_contract,
        clauses=[],
        jurisdiction="US",
        date_created=datetime.now()
    )
    
    # Analyze document
    analysis = assistant.analyze_document(document)
    
    # Display results
    print("\n" + "="*70)
    print("LEGAL DOCUMENT ANALYSIS")
    print("="*70)
    print(f"\nDocument: {analysis['title']}")
    print(f"Document ID: {analysis['document_id']}")
    
    print("\n📋 Identified Clauses:")
    for clause in analysis['clauses_identified']:
        print(f"  • {clause['type'].upper()} (Importance: {clause['importance']})")
        print(f"    {clause['content'][:100]}...")
    
    print("\n⚖️ Contractual Obligations:")
    for i, obligation in enumerate(analysis['obligations'][:3], 1):
        print(f"  {i}. {obligation['text'][:80]}...")
    
    if analysis['missing_clauses']:
        print("\n⚠️ Missing Standard Clauses:")
        for clause in analysis['missing_clauses']:
            print(f"  • {clause}")
    
    if analysis['compliance_violations']:
        print("\n❌ Compliance Violations:")
        for violation in analysis['compliance_violations']:
            print(f"  • [{violation['severity'].upper()}] {violation['description']}")
    
    print("\n🎯 Risk Assessment:")
    risk = analysis['risk_assessment']
    print(f"  Overall Risk: {risk['overall_risk']}")
    print(f"  Risk Score: {risk['risk_score']:.2%}")
    print(f"  Risk Factors:")
    for factor, count in risk['risk_factors'].items():
        print(f"    - {factor}: {count}")
    
    print("\n💡 Recommendations:")
    for i, rec in enumerate(analysis['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    # Research example
    print("\n" + "="*70)
    print("LEGAL RESEARCH")
    print("="*70)
    
    research = assistant.research_topic("contract interpretation", "US")
    print(f"\nTopic: {research['topic']}")
    print(f"Jurisdiction: {research['jurisdiction']}")
    
    print("\n📚 Relevant Precedents:")
    for case in research['precedents']:
        print(f"\n  {case['case_name']} ({case['year']})")
        print(f"  Court: {case['court']}")
        print(f"  Relevance: {case['relevance']:.0%}")
        print(f"  Key Holding: {case['key_holding']}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
