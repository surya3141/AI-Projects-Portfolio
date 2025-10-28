"""Automated Code Review System - AI-powered code quality analysis"""
import torch
import torch.nn as nn
import ast
import re
from typing import List, Dict
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class CodeFile:
    file_path: str
    content: str
    language: str

class CodeAnalyzer:
    def __init__(self):
        self.quality_rules = {
            'complexity': self._check_complexity,
            'security': self._check_security,
            'style': self._check_style,
            'documentation': self._check_documentation
        }
    
    def _check_complexity(self, code: str) -> Dict:
        lines = code.split('\n')
        cyclomatic = len([l for l in lines if any(k in l for k in ['if ', 'for ', 'while ', 'and ', 'or '])])
        return {'score': max(0, 10 - cyclomatic/5), 'issues': cyclomatic}
    
    def _check_security(self, code: str) -> Dict:
        vulnerabilities = []
        if 'eval(' in code: vulnerabilities.append('Use of eval()')
        if 'exec(' in code: vulnerabilities.append('Use of exec()')
        return {'score': 10 - len(vulnerabilities)*3, 'issues': vulnerabilities}
    
    def _check_style(self, code: str) -> Dict:
        issues = []
        if '\t' in code: issues.append('Tab characters found')
        lines = code.split('\n')
        long_lines = [i for i, l in enumerate(lines) if len(l) > 100]
        if long_lines: issues.append(f'Lines too long: {len(long_lines)}')
        return {'score': max(0, 10 - len(issues)*2), 'issues': issues}
    
    def _check_documentation(self, code: str) -> Dict:
        doc_strings = len(re.findall(r'\"\"\".*?\"\"\"', code, re.DOTALL))
        functions = len(re.findall(r'def \w+\(', code))
        coverage = doc_strings / max(functions, 1)
        return {'score': coverage * 10, 'coverage': coverage}
    
    def analyze(self, code_file: CodeFile) -> Dict:
        results = {}
        for rule_name, check_func in self.quality_rules.items():
            results[rule_name] = check_func(code_file.content)
        
        overall_score = sum(r['score'] for r in results.values()) / len(results)
        
        return {
            'file_path': code_file.file_path,
            'overall_score': overall_score,
            'grade': self._get_grade(overall_score),
            'details': results,
            'refactoring_suggestions': self._generate_suggestions(results)
        }
    
    def _get_grade(self, score: float) -> str:
        if score >= 9: return 'A'
        if score >= 7: return 'B'
        if score >= 5: return 'C'
        if score >= 3: return 'D'
        return 'F'
    
    def _generate_suggestions(self, results: Dict) -> List[str]:
        suggestions = []
        if results['complexity']['score'] < 7:
            suggestions.append('Reduce code complexity by breaking down functions')
        if results['security']['issues']:
            suggestions.append('Address security vulnerabilities')
        if results['documentation']['coverage'] < 0.7:
            suggestions.append('Add more docstrings to functions')
        return suggestions

def main():
    analyzer = CodeAnalyzer()
    
    sample_code = '''
def process_data(data):
    """Process input data"""
    result = []
    for item in data:
        if item > 0:
            result.append(item * 2)
    return result

def unsafe_function(user_input):
    eval(user_input)
'''
    
    code_file = CodeFile('example.py', sample_code, 'python')
    analysis = analyzer.analyze(code_file)
    
    print("\n" + "="*70)
    print("AUTOMATED CODE REVIEW")
    print("="*70)
    print(f"\nFile: {analysis['file_path']}")
    print(f"Overall Score: {analysis['overall_score']:.1f}/10")
    print(f"Grade: {analysis['grade']}")
    print("\nDetails:")
    for category, details in analysis['details'].items():
        print(f"  {category.capitalize()}: {details['score']:.1f}/10")
    print("\nSuggestions:")
    for suggestion in analysis['refactoring_suggestions']:
        print(f"  • {suggestion}")
    print("="*70)

if __name__ == "__main__":
    main()
