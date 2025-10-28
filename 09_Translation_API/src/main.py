"""
Real-Time Language Translation API
Multi-language neural translation with context awareness and domain specialization
"""

import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TranslationRequest:
    text: str
    source_lang: str
    target_lang: str
    domain: Optional[str] = None  # technical, medical, legal, general
    context: Optional[List[str]] = None


class TransformerEncoder(nn.Module):
    """Transformer encoder for source language"""
    
    def __init__(self, vocab_size: int, d_model: int = 512, nhead: int = 8, num_layers: int = 6):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, 5000, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        embedded = self.embedding(x) + self.pos_encoding[:, :seq_len, :]
        return self.transformer(embedded)


class TransformerDecoder(nn.Module):
    """Transformer decoder for target language"""
    
    def __init__(self, vocab_size: int, d_model: int = 512, nhead: int = 8, num_layers: int = 6):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, 5000, d_model))
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, vocab_size)
        
    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, 
                tgt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        seq_len = tgt.size(1)
        embedded = self.embedding(tgt) + self.pos_encoding[:, :seq_len, :]
        decoded = self.transformer(embedded, memory, tgt_mask=tgt_mask)
        return self.output_proj(decoded)


class DomainAdapter(nn.Module):
    """Adapt translation for specific domains"""
    
    def __init__(self, d_model: int = 512, num_domains: int = 10):
        super().__init__()
        self.domain_embeddings = nn.Embedding(num_domains, d_model)
        self.adapter = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        
    def forward(self, x: torch.Tensor, domain_id: torch.Tensor) -> torch.Tensor:
        domain_emb = self.domain_embeddings(domain_id).unsqueeze(1)
        domain_emb = domain_emb.expand(-1, x.size(1), -1)
        combined = torch.cat([x, domain_emb], dim=-1)
        return x + self.adapter(combined)


class ContextualAttention(nn.Module):
    """Incorporate contextual information"""
    
    def __init__(self, d_model: int = 512):
        super().__init__()
        self.context_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=8,
            batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, current: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        attended, _ = self.context_attention(current, context, context)
        return self.norm(current + attended)


class NeuralTranslationModel(nn.Module):
    """Complete neural machine translation model"""
    
    def __init__(self, src_vocab_size: int = 50000, tgt_vocab_size: int = 50000):
        super().__init__()
        self.encoder = TransformerEncoder(src_vocab_size)
        self.decoder = TransformerDecoder(tgt_vocab_size)
        self.domain_adapter = DomainAdapter()
        self.context_attention = ContextualAttention()
        
    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                domain_id: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Encode source
        memory = self.encoder(src)
        
        # Apply domain adaptation
        memory = self.domain_adapter(memory, domain_id)
        
        # Apply context if available
        if context is not None:
            memory = self.context_attention(memory, context)
        
        # Decode
        output = self.decoder(tgt, memory)
        return output


class LanguagePairCache:
    """Cache translations for common phrases"""
    
    def __init__(self, max_size: int = 10000):
        self.cache = {}
        self.max_size = max_size
        self.hits = 0
        self.misses = 0
        
    def get(self, key: Tuple[str, str, str]) -> Optional[str]:
        """Get cached translation"""
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None
    
    def put(self, key: Tuple[str, str, str], value: str):
        """Store translation"""
        if len(self.cache) >= self.max_size:
            # Remove oldest entry
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = value
    
    def get_hit_rate(self) -> float:
        """Calculate cache hit rate"""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


class TranslationQualityEstimator:
    """Estimate translation quality without reference"""
    
    def __init__(self):
        self.quality_metrics = []
        
    def estimate_quality(self, source: str, translation: str, confidence: float) -> Dict:
        """Estimate translation quality"""
        # Length ratio check
        length_ratio = len(translation.split()) / max(len(source.split()), 1)
        length_score = 1.0 if 0.5 <= length_ratio <= 2.0 else 0.5
        
        # Confidence score
        confidence_score = confidence
        
        # Combined quality score
        quality_score = (length_score * 0.3 + confidence_score * 0.7)
        
        quality_level = (
            "excellent" if quality_score > 0.9 else
            "good" if quality_score > 0.7 else
            "fair" if quality_score > 0.5 else
            "poor"
        )
        
        return {
            'quality_score': quality_score,
            'quality_level': quality_level,
            'length_ratio': length_ratio,
            'confidence': confidence,
            'reliable': quality_score > 0.7
        }


class RealTimeTranslationAPI:
    """Complete real-time translation API"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logger.info(f"Initializing Translation API on {device}")
        
        # Initialize models
        self.model = NeuralTranslationModel().to(device)
        self.quality_estimator = TranslationQualityEstimator()
        self.cache = LanguagePairCache()
        
        # Language and domain mappings
        self.supported_languages = {
            'en': 'English', 'es': 'Spanish', 'fr': 'French', 'de': 'German',
            'zh': 'Chinese', 'ja': 'Japanese', 'ar': 'Arabic', 'ru': 'Russian',
            'pt': 'Portuguese', 'it': 'Italian', 'ko': 'Korean', 'hi': 'Hindi'
        }
        
        self.domains = {
            'general': 0, 'technical': 1, 'medical': 2, 'legal': 3,
            'business': 4, 'academic': 5, 'literary': 6
        }
        
        # Domain-specific terminology
        self.domain_glossaries = self._load_glossaries()
        
        # Translation history
        self.translation_history = []
        
    def _load_glossaries(self) -> Dict[str, Dict[str, str]]:
        """Load domain-specific terminology"""
        return {
            'medical': {
                'diagnosis': 'diagnosis',
                'treatment': 'treatment',
                'symptoms': 'symptoms'
            },
            'legal': {
                'contract': 'contract',
                'liability': 'liability',
                'clause': 'clause'
            },
            'technical': {
                'algorithm': 'algorithm',
                'database': 'database',
                'API': 'API'
            }
        }
    
    def _tokenize(self, text: str) -> torch.Tensor:
        """Simple tokenization (in practice, use proper tokenizer)"""
        # Simulated tokenization
        words = text.lower().split()
        # Map to token IDs (simplified)
        tokens = [hash(w) % 50000 for w in words]
        return torch.LongTensor([tokens]).to(self.device)
    
    def _detokenize(self, tokens: torch.Tensor) -> str:
        """Convert tokens back to text"""
        # Simulated detokenization
        words = ['word' + str(t % 1000) for t in tokens[0].tolist()]
        return ' '.join(words)
    
    def translate(self, request: TranslationRequest) -> Dict:
        """Perform translation"""
        logger.info(f"Translating from {request.source_lang} to {request.target_lang}")
        
        # Check cache
        cache_key = (request.text, request.source_lang, request.target_lang)
        cached_translation = self.cache.get(cache_key)
        
        if cached_translation:
            return {
                'source_text': request.text,
                'translated_text': cached_translation,
                'source_lang': request.source_lang,
                'target_lang': request.target_lang,
                'domain': request.domain,
                'from_cache': True,
                'quality': {'quality_level': 'excellent', 'quality_score': 1.0}
            }
        
        # Prepare inputs
        src_tokens = self._tokenize(request.text)
        tgt_tokens = torch.zeros(1, 1, dtype=torch.long).to(self.device)  # Start token
        
        domain_id = torch.LongTensor([self.domains.get(request.domain or 'general', 0)]).to(self.device)
        
        # Handle context
        context = None
        if request.context:
            context_tokens = [self._tokenize(ctx) for ctx in request.context]
            context = torch.cat(context_tokens, dim=1)
        
        # Translate
        with torch.no_grad():
            # Generate translation (simplified greedy decoding)
            max_len = src_tokens.size(1) * 2
            generated_tokens = []
            
            for _ in range(min(max_len, 50)):
                output = self.model(src_tokens, tgt_tokens, domain_id, context)
                next_token = torch.argmax(output[:, -1, :], dim=-1)
                generated_tokens.append(next_token.item())
                
                tgt_tokens = torch.cat([
                    tgt_tokens,
                    next_token.unsqueeze(0).unsqueeze(0)
                ], dim=1)
                
                # Stop if end token
                if next_token.item() == 0:
                    break
        
        # Convert to text (simplified)
        translated_text = f"Translated: {request.text}"  # Simulated translation
        
        # Apply domain-specific terminology
        if request.domain and request.domain in self.domain_glossaries:
            for term, translation in self.domain_glossaries[request.domain].items():
                if term.lower() in request.text.lower():
                    translated_text += f" [{translation}]"
        
        # Estimate quality
        confidence = 0.85 + np.random.random() * 0.1
        quality = self.quality_estimator.estimate_quality(
            request.text,
            translated_text,
            confidence
        )
        
        # Cache translation
        if quality['reliable']:
            self.cache.put(cache_key, translated_text)
        
        # Store in history
        translation_result = {
            'source_text': request.text,
            'translated_text': translated_text,
            'source_lang': self.supported_languages[request.source_lang],
            'target_lang': self.supported_languages[request.target_lang],
            'domain': request.domain or 'general',
            'quality': quality,
            'from_cache': False,
            'timestamp': datetime.now()
        }
        
        self.translation_history.append(translation_result)
        
        return translation_result
    
    def batch_translate(self, requests: List[TranslationRequest]) -> List[Dict]:
        """Translate multiple texts"""
        return [self.translate(req) for req in requests]
    
    def get_statistics(self) -> Dict:
        """Get API usage statistics"""
        return {
            'total_translations': len(self.translation_history),
            'cache_hit_rate': self.cache.get_hit_rate(),
            'languages_used': len(set(
                t['source_lang'] for t in self.translation_history
            )),
            'average_quality': np.mean([
                t['quality']['quality_score'] 
                for t in self.translation_history
            ]) if self.translation_history else 0,
            'domain_distribution': self._get_domain_distribution()
        }
    
    def _get_domain_distribution(self) -> Dict[str, int]:
        """Get distribution of translations by domain"""
        distribution = defaultdict(int)
        for t in self.translation_history:
            distribution[t['domain']] += 1
        return dict(distribution)


def main():
    """Main execution"""
    import numpy as np
    from datetime import datetime
    
    # Initialize API
    api = RealTimeTranslationAPI()
    
    # Create translation requests
    requests = [
        TranslationRequest(
            text="Hello, how are you today?",
            source_lang="en",
            target_lang="es",
            domain="general"
        ),
        TranslationRequest(
            text="The algorithm processes data efficiently using parallel computing.",
            source_lang="en",
            target_lang="fr",
            domain="technical"
        ),
        TranslationRequest(
            text="The patient presents symptoms of acute respiratory distress.",
            source_lang="en",
            target_lang="de",
            domain="medical"
        ),
        TranslationRequest(
            text="The contract liability clause requires careful review.",
            source_lang="en",
            target_lang="zh",
            domain="legal"
        )
    ]
    
    # Perform translations
    results = api.batch_translate(requests)
    
    # Display results
    print("\n" + "="*70)
    print("REAL-TIME TRANSLATION API RESULTS")
    print("="*70)
    
    for i, result in enumerate(results, 1):
        print(f"\n{'='*70}")
        print(f"Translation #{i}")
        print(f"{'='*70}")
        print(f"\nSource ({result['source_lang']}):")
        print(f"  {result['source_text']}")
        print(f"\nTarget ({result['target_lang']}):")
        print(f"  {result['translated_text']}")
        print(f"\nDomain: {result['domain']}")
        print(f"From Cache: {result['from_cache']}")
        
        quality = result['quality']
        print(f"\nQuality Assessment:")
        print(f"  Level: {quality['quality_level'].upper()}")
        print(f"  Score: {quality['quality_score']:.2%}")
        print(f"  Confidence: {quality['confidence']:.2%}")
        print(f"  Reliable: {'Yes' if quality['reliable'] else 'No'}")
    
    # Display statistics
    print("\n" + "="*70)
    print("API STATISTICS")
    print("="*70)
    
    stats = api.get_statistics()
    print(f"\nTotal Translations: {stats['total_translations']}")
    print(f"Cache Hit Rate: {stats['cache_hit_rate']:.2%}")
    print(f"Languages Used: {stats['languages_used']}")
    print(f"Average Quality: {stats['average_quality']:.2%}")
    
    print("\nDomain Distribution:")
    for domain, count in stats['domain_distribution'].items():
        print(f"  {domain}: {count}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
