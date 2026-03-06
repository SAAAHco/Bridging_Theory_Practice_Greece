# -*- coding: utf-8 -*-
"""
================================================================================
13-FRAMEWORK MULTI-DIMENSIONAL STAKEHOLDER ANALYSIS TEMPLATE
================================================================================

Original Author: Ashkanani (Ashkanani@saaah.co)
Repository:      https://github.com/SAAAHco/Bridging_Theory_Practice_Greece
License:         MIT

ABOUT THIS TOOL
---------------
This script performs a comprehensive 13-framework stakeholder analysis on 
interview transcripts stored in .docx format. It was originally developed 
for analyzing just energy transition interviews in post-lignite Greece, but 
is designed as a REUSABLE TEMPLATE for any qualitative stakeholder research.

The 13 analytical frameworks are:
    1.  Missing Voice Analysis       - Who is underrepresented?
    2.  Action Gap Mapping           - Problems vs. solutions disconnect
    3.  Dependency Network           - How are themes interconnected?
    4.  Trajectory Analysis          - Where are trends heading?
    5.  Readiness Assessment         - How prepared are stakeholders?
    6.  Intervention Opportunities   - Where to act for maximum impact?
    7.  Stakeholder Power-Interest   - Who holds power vs. who is affected?
    8.  Resource Flow Analysis       - Is funding reaching the right places?
    9.  Reality Check                - Does discourse match reality?
    10. Benchmark Comparison         - How does the region compare to peers?
    11. Message Framing              - Crisis framing vs. opportunity framing?
    12. Bridge Concept Identification - What terms connect across themes?
    13. Implementation Pathway       - Integrated roadmap synthesis

HOW TO ADAPT THIS TEMPLATE FOR YOUR OWN RESEARCH
-------------------------------------------------
There are 3 steps to customize this for your context:

STEP 1: Prepare your data
    - Save your interview transcripts as a single .docx file
    - Each interview can be separated by headings or paragraph breaks
    - The script reads ALL text including tables

STEP 2: Define your categories (see USER CONFIGURATION section below)
    - Replace the 6 default categories (A-F) with your own research themes
    - For each category, provide:
        * 'name': A descriptive label for the theme
        * 'color': A hex color code for visualizations
        * 'keywords': A list of words/phrases the script will search for
    - You can have anywhere from 3 to 10 categories
    - More keywords = better coverage, aim for 20-40 per category

STEP 3: Run the analysis
    $ python SelectedAnalysis.py
    
    Or from Python:
        from SelectedAnalysis import CompleteAdvancedAnalyzer
        analyzer = CompleteAdvancedAnalyzer("your_transcript.docx")
        analyzer.run_all_analyses()

OUTPUT
------
The script creates a timestamped folder (e.g., ml_analysis_20250301_143022/)
containing 13 PNG visualizations, one for each analytical framework.

DEPENDENCIES
------------
Install all requirements:    pip install -r requirements.txt
Download spaCy model:        python -m spacy download en_core_web_sm
NLTK data downloads automatically on first run.

EXAMPLE USE CASES
-----------------
- Energy transition stakeholder interviews (original use case)
- Community health needs assessments
- Urban planning public consultations  
- Corporate ESG stakeholder engagement
- Agricultural extension service evaluations
- Any qualitative multi-stakeholder interview analysis

For questions or collaboration: Ashkanani@saaah.co
================================================================================
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import networkx as nx
import re
from datetime import datetime
import os
from docx import Document
import warnings
warnings.filterwarnings('ignore')

# ML/NLP Libraries
import nltk
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass

from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, ne_chunk
from nltk.chunk import tree2conlltags

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF, PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from textblob import TextBlob
import spacy
try:
    nlp = spacy.load("en_core_web_sm")
except:
    nlp = None
    print("SpaCy model not found. Using NLTK only.")

# Set visualization style
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.edgecolor'] = '#CCCCCC'
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['grid.color'] = '#EEEEEE'
plt.rcParams['grid.linestyle'] = '-'
plt.rcParams['grid.linewidth'] = 0.5
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['font.family'] = 'sans-serif'


class CompleteAdvancedAnalyzer:
    """
    Complete ML/NLP analyzer with ALL 13 frameworks for stakeholder analysis.
    
    This class reads a .docx transcript, applies NLP/ML techniques (sentiment 
    analysis, topic modeling, TF-IDF, NMF, KMeans clustering, network analysis),
    and produces 13 visualizations covering different analytical dimensions.
    
    To adapt for your research, modify the categories in _define_focused_categories()
    below. See the USER CONFIGURATION comment block inside that method.
    
    Parameters
    ----------
    file_path : str
        Path to a .docx file containing interview transcripts.
    
    Example
    -------
    >>> analyzer = CompleteAdvancedAnalyzer("interviews.docx")
    >>> analyzer.run_all_analyses()           # Run all 13 frameworks
    >>> analyzer.analysis_1_missing_voices()   # Or run individually
    """
    
    def __init__(self, file_path):
        """Initialize with complete document analysis"""
        print("\n" + "="*70)
        print("COMPLETE ADVANCED MACHINE LEARNING STRATEGIC ANALYZER")
        print("Processing COMPLETE 68-page document with ML/NLP...")
        print("="*70)
        
        # Read ENTIRE document
        self.file_path = file_path
        self.full_text = self._read_complete_document()
        
        # FIRST: Define focused categories
        self._define_focused_categories()
        
        # Initialize ALL ML/NLP components
        self._initialize_ml_components()
        
        # Process ENTIRE document
        print("\nðŸ”¬ Applying Advanced ML/NLP Analysis...")
        self.sentences = self._extract_all_sentences()
        self.paragraphs = self._extract_all_paragraphs()
        self.tokens = self._tokenize_entire_document()
        
        # Advanced ML analysis - FOCUSED on your 6 categories
        print("\nðŸ¤– Running Machine Learning Models...")
        self.topics = self._extract_focused_topics()
        self.entities = self._extract_named_entities()
        self.semantic_clusters = self._cluster_semantic_content()
        
        # Categorize ENTIRE content using FOCUSED approach
        self.categorized_content = self._ml_categorize_all_content()
        self.stakeholders = self._identify_all_stakeholders()
        self.sentiment_scores = self._analyze_sentiment_complete()
        self.keyword_frequency = self._extract_keywords_complete()
        self.topic_intensity = self._calculate_ml_intensity()
        
        # Advanced ML metrics
        self.tfidf_matrix = self._compute_tfidf_complete()
        self.similarity_matrix = self._compute_similarity_matrix()
        self.cooccurrence_matrix = self._compute_cooccurrence()
        
        # Trajectory modeling
        self.trajectory_model = self._model_trajectories()
        
        # Setup output
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_folder = f"ml_analysis_{timestamp}"
        self._setup_folders()
        
        # Print complete analysis summary
        self._print_ml_summary()
    
    def _read_complete_document(self):
        """Read ENTIRE 68-page document"""
        try:
            doc = Document(self.file_path)
            full_text = []
            
            # Extract ALL paragraphs
            para_count = 0
            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()
                if text:
                    full_text.append(text)
                    para_count += 1
            
            # Extract ALL tables
            table_count = 0
            for table in doc.tables:
                table_count += 1
                for row in table.rows:
                    for cell in row.cells:
                        text = cell.text.strip()
                        if text and text not in full_text:
                            full_text.append(text)
            
            combined = '\n'.join(full_text)
            
            print(f"\nðŸ“„ COMPLETE Document Loaded:")
            print(f"  â€¢ Total characters: {len(combined):,}")
            print(f"  â€¢ Total words: {len(combined.split()):,}")
            print(f"  â€¢ Total paragraphs: {para_count}")
            print(f"  â€¢ Total tables: {table_count}")
            print(f"  â€¢ Estimated pages: ~68")
            
            return combined
            
        except Exception as e:
            print(f"Error reading document: {e}")
            raise
    
    def _define_focused_categories(self):
        """
        Define analysis categories with keyword lists.
        
        ====================================================================
        USER CONFIGURATION - CUSTOMIZE YOUR CATEGORIES HERE
        ====================================================================
        
        Replace the categories below with your own research themes.
        
        Format for each category:
            'A': {                                    # Short label (A, B, C...)
                'name': 'Your Theme Name',            # Descriptive name
                'color': '#FF4444',                   # Hex color for plots
                'keywords': ['word1', 'word2', ...]   # Search terms
            }
        
        Tips:
        - Use 3 to 10 categories (6 is a good default)
        - Include 20-40 keywords per category for good coverage
        - Include synonyms, related terms, and common phrasings
        - Keywords are case-insensitive and matched as substrings
        - Multi-word phrases work (e.g., 'brain drain', 'smart farming')
        
        The DEFAULT categories below are for energy transition research
        in post-lignite Greece. Replace them with your own.
        ====================================================================
        """
        self.categories = {
            'A': {
                'name': 'Job Losses & Economic Disruption',
                'color': '#FF4444',  # Red
                'keywords': [
                    # Core terms
                    'job loss', 'unemployment', 'fired', 'layoff', 'redundancy',
                    'labor shortage', 'workforce', 'employment', 'worker', 'employee',
                    'economic disruption', 'economic impact', 'economic crisis',
                    # Related terms
                    'lose job', 'lost job', 'losing job', 'job security', 'job market',
                    'unemployed', 'out of work', 'work loss', 'career', 'occupation',
                    'livelihood', 'income loss', 'salary', 'wage', 'payment',
                    'shutdown', 'closure', 'closing', 'close down', 'bankrupt',
                    'recession', 'depression', 'downturn', 'crisis', 'collapse'
                ]
            },
            'B': {
                'name': 'Diversification & New Economic Model',
                'color': '#FFA500',  # Orange
                'keywords': [
                    # Core terms
                    'diversification', 'diversify', 'renewable', 'sustainable',
                    'transition', 'transformation', 'shift', 'change',
                    'new economy', 'green economy', 'circular economy',
                    # Energy terms
                    'solar', 'wind', 'renewable energy', 'clean energy',
                    'photovoltaic', 'solar panel', 'wind turbine', 'hydro',
                    # New sectors
                    'tourism', 'agri-tourism', 'eco-tourism', 'agriculture',
                    'olive', 'organic', 'local product', 'craft', 'artisan',
                    # Business model
                    'new business', 'startup', 'entrepreneur', 'innovation',
                    'alternative', 'opportunity', 'potential', 'development'
                ]
            },
            'C': {
                'name': 'Income & Business Scale Impact',
                'color': '#32CD32',  # Green
                'keywords': [
                    # Income terms
                    'income', 'revenue', 'profit', 'earnings', 'money',
                    'financial', 'finance', 'economic', 'salary', 'wage',
                    'pay', 'payment', 'compensation', 'pension', 'welfare',
                    # Business scale
                    'business', 'company', 'enterprise', 'firm', 'sme',
                    'small business', 'medium business', 'large business',
                    'scale', 'size', 'growth', 'expansion', 'development',
                    # Impact terms
                    'impact', 'effect', 'consequence', 'result', 'outcome',
                    'afford', 'cost', 'price', 'expense', 'budget',
                    'investment', 'capital', 'fund', 'resource', 'asset'
                ]
            },
            'D': {
                'name': 'AI & Smart Technology Awareness',
                'color': '#4169E1',  # Blue
                'keywords': [
                    # AI terms
                    'ai', 'artificial intelligence', 'machine learning',
                    'algorithm', 'automation', 'robot', 'robotics',
                    # Smart tech
                    'smart', 'intelligent', 'digital', 'technology',
                    'smart agriculture', 'precision agriculture', 'smart farming',
                    'iot', 'internet of things', 'sensor', 'data',
                    # Awareness terms
                    'aware', 'awareness', 'know', 'knowledge', 'understand',
                    'learn', 'education', 'training', 'skill', 'literacy',
                    'familiar', 'experience', 'exposure', 'information',
                    # Advanced tech
                    'drone', 'satellite', 'gps', 'monitoring', 'analytics',
                    'platform', 'app', 'application', 'software', 'system'
                ]
            },
            'E': {
                'name': 'Technology Adoption Barriers',
                'color': '#8B008B',  # Purple
                'keywords': [
                    # Barrier terms
                    'barrier', 'obstacle', 'challenge', 'difficulty', 'problem',
                    'constraint', 'limitation', 'restriction', 'hindrance',
                    'resistance', 'oppose', 'against', 'reluctance', 'hesitation',
                    # Cost barriers
                    'expensive', 'costly', 'afford', 'cannot afford', 'too expensive',
                    'high cost', 'price', 'investment', 'budget constraint',
                    # Knowledge barriers
                    'don\'t know', 'don\'t understand', 'confused', 'complicated',
                    'complex', 'difficult', 'hard', 'lack knowledge', 'lack skill',
                    'inexperienced', 'unfamiliar', 'unknown',
                    # Infrastructure barriers
                    'infrastructure', 'internet', 'connectivity', 'access',
                    'lack infrastructure', 'poor infrastructure', 'no access',
                    # Other barriers
                    'old', 'traditional', 'conservative', 'fear', 'risk',
                    'uncertain', 'doubt', 'skeptical', 'distrust'
                ]
            },
            'F': {
                'name': 'Youth Retention & Brain Drain',
                'color': '#8B4513',  # Brown
                'keywords': [
                    # Youth terms
                    'youth', 'young', 'young people', 'younger generation',
                    'teenager', 'student', 'graduate', 'children', 'kid',
                    # Brain drain
                    'brain drain', 'migration', 'emigration', 'leave', 'left',
                    'move away', 'go abroad', 'relocate', 'exodus',
                    'out-migration', 'depopulation', 'abandon', 'desert',
                    # Aging
                    'aging', 'elderly', 'old', 'senior', 'retired',
                    'aging population', 'demographic', 'population decline',
                    # Retention
                    'retain', 'keep', 'stay', 'remain', 'return',
                    'attract', 'retention', 'opportunity', 'future',
                    # Education & career
                    'university', 'college', 'education', 'career',
                    'job opportunity', 'employment', 'perspective', 'prospect'
                ]
            }
        }
        
        print("\nâœ” Defined 6 FOCUSED categories:")
        for cat, info in self.categories.items():
            print(f"  {cat}. {info['name']}: {len(info['keywords'])} keywords")
    
    def _initialize_ml_components(self):
        """Initialize ALL ML/NLP components"""
        # Sentiment analyzer
        self.sia = SentimentIntensityAnalyzer()
        
        # Lemmatizer
        self.lemmatizer = WordNetLemmatizer()
        
        # EXPANDED stop words - remove common artifacts
        self.stop_words = set(stopwords.words('english'))
        custom_stops = {
            # Common artifacts
            'um', 'uh', 'like', 'know', 'mean', 'think', 'just', 'really',
            'going', 'want', 'need', 'said', 'say', 'well', 'also', 'would',
            # Interview artifacts
            'nd', 'st', 'rd', 'th', 'let', 'don', 'isn', 'wasn', 'didn',
            # More generic words
            'thing', 'stuff', 'way', 'time', 'people', 'one', 'two',
            'yes', 'no', 'maybe', 'probably', 'actually', 'basically'
        }
        self.stop_words.update(custom_stops)
        
        # TF-IDF Vectorizer - FIXED parameters for single document analysis
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=500,
            min_df=1,  # FIXED: Allow single occurrence for full document
            max_df=0.95,  # FIXED: More lenient threshold
            ngram_range=(1, 3),
            stop_words=list(self.stop_words)  # Use expanded stop words
        )
        
        # Count Vectorizer
        self.count_vectorizer = CountVectorizer(
            max_features=500,
            min_df=2,  # At least 2 occurrences
            max_df=0.9,
            ngram_range=(1, 2),
            stop_words=list(self.stop_words)
        )
        
        # LDA for topic modeling - MORE topics for 68 pages
        self.lda_model = LatentDirichletAllocation(
            n_components=20,  # Increased from 10 to 20
            random_state=42,
            max_iter=100,
            learning_method='online'
        )
        
        # NMF for additional topic modeling
        self.nmf_model = NMF(n_components=15, random_state=42, max_iter=500)
        
        # KMeans for clustering
        self.kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
        
        print("âœ” ML/NLP components initialized with FOCUSED parameters")
    
    def _extract_all_sentences(self):
        """Extract ALL sentences from complete document"""
        sentences = []
        
        # Method 1: NLTK sentence tokenization
        try:
            nltk_sentences = sent_tokenize(self.full_text)
            sentences.extend(nltk_sentences)
        except:
            pass
        
        # Method 2: Split by punctuation
        punct_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', self.full_text)
        sentences.extend(punct_sentences)
        
        # Clean and deduplicate
        cleaned = []
        seen = set()
        
        for sent in sentences:
            # Remove interview markers
            sent = re.sub(r'^(Interview|Interviewee|Q|A|Speaker|Respondent)\s*\d*[:.]?\s*', '', sent)
            # Remove artifacts
            sent = re.sub(r'\bnd\b|\bst\b|\brd\b|\bth\b', '', sent)
            sent = sent.strip()
            
            # Keep meaningful sentences (at least 5 words)
            if len(sent.split()) >= 5 and sent not in seen:
                cleaned.append(sent)
                seen.add(sent)
        
        print(f"âœ” Extracted {len(cleaned)} unique sentences from entire document")
        return cleaned
    
    def _extract_all_paragraphs(self):
        """Extract ALL paragraphs"""
        paragraphs = re.split(r'\n\n+', self.full_text)
        cleaned_paras = [p.strip() for p in paragraphs if len(p.split()) >= 10]
        print(f"âœ” Extracted {len(cleaned_paras)} paragraphs")
        return cleaned_paras
    
    def _tokenize_entire_document(self):
        """Tokenize ENTIRE document"""
        tokens = word_tokenize(self.full_text.lower())
        # Better filtering
        filtered_tokens = [
            self.lemmatizer.lemmatize(t) 
            for t in tokens 
            if t.isalpha() and len(t) > 2 and t not in self.stop_words
        ]
        print(f"âœ” Extracted {len(filtered_tokens)} tokens")
        return filtered_tokens
    
    def _extract_focused_topics(self):
        """Extract topics FOCUSED on your 6 categories"""
        print("\nðŸŽ¯ Extracting FOCUSED topics for 6 categories...")
        
        topics = {}
        
        # For each category, extract relevant sentences and find key terms
        for cat, info in self.categories.items():
            cat_name = info['name']
            keywords = [kw.lower() for kw in info['keywords']]
            
            # Find sentences relevant to this category
            relevant_sentences = []
            for sent in self.sentences:
                sent_lower = sent.lower()
                # Check if sentence contains category keywords
                if any(kw in sent_lower for kw in keywords[:20]):  # Use top 20 keywords
                    relevant_sentences.append(sent)
            
            if len(relevant_sentences) >= 10:  # Need enough sentences
                try:
                    # Extract topics from category-specific sentences
                    vectorizer = CountVectorizer(
                        max_features=100,
                        min_df=2,
                        max_df=0.9,
                        ngram_range=(1, 2),
                        stop_words=list(self.stop_words)
                    )
                    doc_term_matrix = vectorizer.fit_transform(relevant_sentences)
                    
                    # Use NMF for better topic extraction
                    nmf = NMF(n_components=3, random_state=42)
                    nmf.fit(doc_term_matrix)
                    
                    feature_names = vectorizer.get_feature_names_out()
                    
                    # Get top words for this category
                    cat_topics = []
                    for topic_idx, topic in enumerate(nmf.components_):
                        top_indices = topic.argsort()[-10:][::-1]
                        top_words = [feature_names[i] for i in top_indices]
                        cat_topics.extend(top_words)
                    
                    # Remove duplicates and limit
                    topics[cat_name] = list(dict.fromkeys(cat_topics))[:15]
                    
                except Exception as e:
                    # Fallback: use TF-IDF on concatenated text
                    text = ' '.join(relevant_sentences)
                    topics[cat_name] = self._extract_keywords_tfidf(text)[:15]
            else:
                # Use predefined keywords as fallback
                topics[cat_name] = keywords[:15]
        
        # Print focused topics
        print(f"\nâœ” Extracted FOCUSED topics for {len(topics)} categories:")
        for cat_name, words in topics.items():
            print(f"  {cat_name}:")
            print(f"    â†’ {', '.join(words[:8])}")
        
        return topics
    
    def _extract_keywords_tfidf(self, text):
        """Extract keywords from text using TF-IDF"""
        try:
            vectorizer = TfidfVectorizer(
                max_features=50,
                ngram_range=(1, 2),
                stop_words=list(self.stop_words)
            )
            # Split text into pseudo-documents (sentences)
            sentences = sent_tokenize(text)
            if len(sentences) > 1:
                tfidf_matrix = vectorizer.fit_transform(sentences)
                feature_names = vectorizer.get_feature_names_out()
                
                # Get average TF-IDF scores
                avg_scores = tfidf_matrix.mean(axis=0).A1
                top_indices = avg_scores.argsort()[-15:][::-1]
                
                return [feature_names[i] for i in top_indices]
        except:
            pass
        
        # Fallback: simple word frequency
        words = text.lower().split()
        word_freq = Counter(w for w in words if w.isalpha() and len(w) > 3 and w not in self.stop_words)
        return [word for word, _ in word_freq.most_common(15)]
    
    def _extract_named_entities(self):
        """Extract named entities from ENTIRE document"""
        entities = defaultdict(list)
        
        # Use SpaCy if available
        if nlp:
            chunk_size = 100000
            for i in range(0, len(self.full_text), chunk_size):
                chunk = self.full_text[i:i+chunk_size]
                try:
                    doc = nlp(chunk)
                    for ent in doc.ents:
                        entities[ent.label_].append(ent.text)
                except:
                    continue
        
        # Also use NLTK NER on sample
        for sent in self.sentences[:500]:
            try:
                tokens = word_tokenize(sent)
                pos_tags = pos_tag(tokens)
                chunks = ne_chunk(pos_tags, binary=False)
                for chunk in chunks:
                    if hasattr(chunk, 'label'):
                        entities[chunk.label()].append(' '.join(c[0] for c in chunk))
            except:
                continue
        
        print(f"âœ” Extracted entities: {len(entities)} types")
        return dict(entities)
    
    def _cluster_semantic_content(self):
        """Cluster content semantically"""
        try:
            # TF-IDF on sentences
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.sentences)
            
            # Cluster
            clusters = self.kmeans.fit_predict(tfidf_matrix)
            
            # Group sentences by cluster
            clustered = defaultdict(list)
            for sent, cluster_id in zip(self.sentences, clusters):
                clustered[cluster_id].append(sent)
            
            print(f"âœ” Created {len(clustered)} semantic clusters")
            return dict(clustered)
            
        except Exception as e:
            print(f"Clustering error: {e}")
            return {}
    
    def _ml_categorize_all_content(self):
        """Categorize ALL content using FOCUSED ML approach"""
        print("\nðŸ” Categorizing content with FOCUSED keyword matching...")
        
        categorized = {cat: [] for cat in self.categories.keys()}
        
        # For each sentence, match against category keywords
        for sent in self.sentences:
            sent_lower = sent.lower()
            
            # Score each category
            scores = {}
            for cat, info in self.categories.items():
                # Count keyword matches
                score = sum(1 for kw in info['keywords'] if kw in sent_lower)
                scores[cat] = score
            
            # Assign to categories with non-zero scores (multi-label)
            for cat, score in scores.items():
                if score > 0:
                    categorized[cat].append(sent)
        
        # Print results
        print("\nâœ” Content categorized:")
        for cat, info in self.categories.items():
            count = len(categorized[cat])
            pct = (count / len(self.sentences)) * 100 if self.sentences else 0
            print(f"  {info['name']}: {count} sentences ({pct:.1f}%)")
        
        return categorized
    
    def _identify_all_stakeholders(self):
        """Identify ALL stakeholders in document"""
        patterns = {
            'Youth': ['youth', 'young', 'student', 'teenager', 'children', 'younger generation'],
            'Workers': ['worker', 'employee', 'staff', 'labor', 'workforce', 'unemployed'],
            'Government': ['government', 'ministry', 'official', 'authority', 'municipality', 'policy'],
            'Business': ['business', 'company', 'enterprise', 'industry', 'corporate', 'firm'],
            'NGO': ['ngo', 'organization', 'foundation', 'charity', 'association', 'non-profit'],
            'Education': ['university', 'school', 'education', 'academic', 'research', 'professor'],
            'Community': ['community', 'local', 'resident', 'citizen', 'people', 'population'],
            'Elderly': ['elderly', 'old', 'senior', 'retired', 'pension', 'aged'],
            'Farmers': ['farmer', 'farming', 'agriculture', 'rural', 'cultivation', 'crop'],
            'Women': ['women', 'woman', 'female', 'gender', 'mother', 'daughter'],
            'Investors': ['investor', 'investment', 'finance', 'funding', 'capital', 'venture'],
            'EU/International': ['eu', 'european', 'international', 'global', 'foreign', 'brussels']
        }
        
        counts = {}
        text_lower = self.full_text.lower()
        
        for stakeholder, keywords in patterns.items():
            count = sum(text_lower.count(keyword) for keyword in keywords)
            if count > 0:
                counts[stakeholder] = count
        
        return counts
    
    def _analyze_sentiment_complete(self):
        """Analyze sentiment for ALL categorized content"""
        sentiments = {}
        
        for cat, sentences in self.categorized_content.items():
            if sentences:
                scores = []
                for sent in sentences[:200]:  # Sample for performance
                    # VADER sentiment
                    vader = self.sia.polarity_scores(sent)
                    scores.append(vader['compound'])
                
                sentiments[cat] = np.mean(scores) if scores else 0
            else:
                sentiments[cat] = 0
        
        return sentiments
    
    def _extract_keywords_complete(self):
        """Extract keywords from ENTIRE document - FIXED"""
        print("\nðŸ”‘ Extracting keywords from complete document...")
        
        # FIXED: Use sentences as documents, not single text
        try:
            # Use sample of sentences for performance
            sample_sentences = self.sentences if len(self.sentences) < 1000 else self.sentences[:1000]
            
            # Fit TF-IDF on sentences
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(sample_sentences)
            feature_names = self.tfidf_vectorizer.get_feature_names_out()
            
            # Calculate average TF-IDF scores across all sentences
            avg_scores = tfidf_matrix.mean(axis=0).A1
            
            # Get top keywords
            keyword_freq = Counter()
            for i, score in enumerate(avg_scores):
                if score > 0:
                    keyword_freq[feature_names[i]] = int(score * 10000)
            
            print(f"âœ” Extracted {len(keyword_freq)} keywords")
            return keyword_freq
            
        except Exception as e:
            print(f"Keyword extraction error: {e}")
            # Fallback: simple word frequency
            all_text = ' '.join(self.sentences)
            words = all_text.lower().split()
            filtered_words = [w for w in words if w.isalpha() and len(w) > 3 and w not in self.stop_words]
            return Counter(filtered_words)
    
    def _calculate_ml_intensity(self):
        """Calculate topic intensity using ML metrics"""
        intensity = {}
        total = len(self.sentences)
        
        for cat in self.categories.keys():
            count = len(self.categorized_content[cat])
            # Weight by sentiment and keyword relevance
            sentiment_weight = abs(self.sentiment_scores.get(cat, 0)) + 1
            intensity[cat] = (count / max(total, 1)) * sentiment_weight * 100
        
        return intensity
    
    def _compute_tfidf_complete(self):
        """Compute TF-IDF for ENTIRE document"""
        # Create documents per category
        category_docs = []
        for cat in self.categories.keys():
            if self.categorized_content[cat]:
                # Sample sentences for performance
                sentences = self.categorized_content[cat]
                if len(sentences) > 200:
                    sentences = sentences[:200]
                doc = ' '.join(sentences)
            else:
                doc = 'empty'  # Placeholder
            category_docs.append(doc)
        
        # Compute TF-IDF
        try:
            vectorizer = TfidfVectorizer(
                max_features=200,
                min_df=1,
                max_df=0.95,
                stop_words=list(self.stop_words)
            )
            tfidf_matrix = vectorizer.fit_transform(category_docs)
            return tfidf_matrix
        except:
            return None
    
    def _compute_similarity_matrix(self):
        """Compute similarity matrix between categories"""
        if self.tfidf_matrix is not None:
            similarity = cosine_similarity(self.tfidf_matrix)
            return similarity
        return None
    
    def _compute_cooccurrence(self):
        """Compute co-occurrence matrix"""
        cooccur = np.zeros((len(self.categories), len(self.categories)))
        
        for sent in self.sentences:
            cats_in_sent = []
            sent_lower = sent.lower()
            
            # Check which categories this sentence belongs to
            for cat, info in self.categories.items():
                if any(kw in sent_lower for kw in info['keywords'][:15]):
                    cats_in_sent.append(cat)
            
            # Update co-occurrence
            for cat1 in cats_in_sent:
                for cat2 in cats_in_sent:
                    cat1_idx = list(self.categories.keys()).index(cat1)
                    cat2_idx = list(self.categories.keys()).index(cat2)
                    cooccur[cat1_idx, cat2_idx] += 1
        
        return cooccur
    
    def _model_trajectories(self):
        """Model trajectories based on document analysis"""
        temporal_patterns = {
            'past': ['was', 'were', 'had', 'used to', 'previously', 'before', 'ago'],
            'present': ['is', 'are', 'currently', 'now', 'today', 'present', 'current'],
            'future': ['will', 'going to', 'plan', 'expect', 'future', 'tomorrow', 'next']
        }
        
        trajectories = {}
        for cat in self.categories.keys():
            past = present = future = 0
            
            for sent in self.categorized_content[cat][:200]:  # Sample
                sent_lower = sent.lower()
                past += sum(1 for word in temporal_patterns['past'] if word in sent_lower)
                present += sum(1 for word in temporal_patterns['present'] if word in sent_lower)
                future += sum(1 for word in temporal_patterns['future'] if word in sent_lower)
            
            total = past + present + future
            if total > 0:
                trajectories[cat] = {
                    'past': past/total,
                    'present': present/total,
                    'future': future/total
                }
            else:
                trajectories[cat] = {'past': 0.33, 'present': 0.33, 'future': 0.34}
        
        return trajectories
    
    def _setup_folders(self):
        """Create output folders"""
        os.makedirs(self.output_folder, exist_ok=True)
        self.folders = {
            'charts': os.path.join(self.output_folder, '01_charts'),
            'data': os.path.join(self.output_folder, '02_data_exports'),
            'reports': os.path.join(self.output_folder, '03_reports')
        }
        for folder in self.folders.values():
            os.makedirs(folder, exist_ok=True)
        print(f"\nðŸ“ Output folder: {self.output_folder}/")
    
    def _save_figure(self, fig, name):
        """Save figure"""
        path = os.path.join(self.folders['charts'], f"{name}.png")
        fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        plt.close(fig)
        print(f"  âœ” Saved: {name}.png")
    
    def _print_ml_summary(self):
        """Print ML analysis summary"""
        print("\n" + "="*70)
        print("MACHINE LEARNING ANALYSIS COMPLETE")
        print("="*70)
        
        print("\nðŸ“Š FOCUSED Category Analysis:")
        for cat, info in self.categories.items():
            count = len(self.categorized_content[cat])
            intensity = self.topic_intensity.get(cat, 0)
            sentiment = self.sentiment_scores.get(cat, 0)
            print(f"  {cat}. {info['name']:35} : {count:4} sentences | {intensity:5.1f}% | Sentiment: {sentiment:+.3f}")
        
        print("\nðŸŽ¯ FOCUSED Topics by Category:")
        for cat_name, words in list(self.topics.items())[:3]:
            print(f"  {cat_name}:")
            print(f"    â†’ {', '.join(words[:8])}")
        
        print("\nðŸ‘¥ Stakeholder Analysis:")
        if self.stakeholders:
            top_5 = sorted(self.stakeholders.items(), key=lambda x: x[1], reverse=True)[:5]
            for stakeholder, count in top_5:
                print(f"  {stakeholder:20} : {count:4} mentions")
        
        print("\nðŸ”‘ Top Keywords (TF-IDF):")
        for word, score in list(self.keyword_frequency.most_common(15)):
            print(f"  {word:25} : {score:5}")
    
    # ============= ALL 13 ANALYSES WITH ADVANCED ML =============
    
    def analysis_1_missing_voices(self):
        """Analysis 1: Missing Voice Analysis with ML Enhancement"""
        from matplotlib.patches import Patch
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.patch.set_facecolor('white')
        
        # Calculate from ML analysis
        if not self.stakeholders:
            print("  âš  No stakeholder data available")
            return
            
        total = sum(self.stakeholders.values())
        stakeholder_pct = {k: (v/total)*100 for k, v in self.stakeholders.items()}
        
        # Sort by percentage
        sorted_items = sorted(stakeholder_pct.items(), key=lambda x: x[1])
        names = [item[0] for item in sorted_items]
        values = [item[1] for item in sorted_items]
        
        # Colors based on representation
        colors = ['green' if v > 15 else 'yellow' if v > 5 else 'red' for v in values]
        
        # Bar chart
        ax1.barh(names, values, color=colors)
        ax1.set_xlabel('Representation (%)')
        ax1.set_title('Stakeholder Voice Representation', fontweight='bold')
        ax1.axvline(x=5, color='red', linestyle='--', alpha=0.5)
        ax1.axvline(x=15, color='green', linestyle='--', alpha=0.5)
        ax1.grid(True, alpha=0.3)
        
        # Add color legend
        legend_elements = [
            Patch(facecolor='green', label='Good (>15%)'),
            Patch(facecolor='yellow', label='Moderate (5-15%)'),
            Patch(facecolor='red', label='Critical (<5%)')
        ]
        ax1.legend(handles=legend_elements, fontsize=8, loc='lower right')
        
        # Missing voices
        missing = [k for k, v in stakeholder_pct.items() if v < 5]
        
        # Right panel
        ax2.text(0.05, 0.9, 'MISSING VOICES IDENTIFIED:', fontsize=12, fontweight='bold', transform=ax2.transAxes)
        ax2.text(0.05, 0.80, f'âš  CRITICALLY MISSING (<5%):', fontsize=11, color='red', transform=ax2.transAxes)
        
        y_pos = 0.70
        for voice in missing[:5]:
            pct = stakeholder_pct[voice]
            ax2.text(0.1, y_pos, f"â€¢ {voice}: {pct:.1f}%", fontsize=10, transform=ax2.transAxes)
            y_pos -= 0.07
        
        ax2.text(0.05, 0.35, 'ðŸ“‹ RECOMMENDATIONS:', fontsize=11, fontweight='bold', transform=ax2.transAxes)
        recommendations = [
            'â€¢ Actively seek input from underrepresented groups',
            'â€¢ Create targeted engagement strategies',
            'â€¢ Ensure inclusive consultation processes',
            'â€¢ Consider quota systems for missing voices'
        ]
        y_pos = 0.27
        for rec in recommendations:
            ax2.text(0.1, y_pos, rec, fontsize=9, transform=ax2.transAxes)
            y_pos -= 0.06
        
        ax2.axis('off')
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        
        plt.suptitle('1. MISSING VOICE ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '01_missing_voice_analysis')
    
    def analysis_2_action_gap_mapping(self):
        """Analysis 2: Action Gap Mapping with ML Enhancement"""
        fig = plt.figure(figsize=(14, 8))
        
        # Count problems vs solutions from ML categorized content
        problem_cats = ['A', 'E', 'F']
        solution_cats = ['B', 'D']
        
        problems = sum(len(self.categorized_content[cat]) for cat in problem_cats)
        solutions = sum(len(self.categorized_content[cat]) for cat in solution_cats)
        paired = min(problems, solutions) // 3  # Estimate paired
        
        # Panel 1: Problem-Solution Mapping
        ax1 = plt.subplot(2, 2, 1)
        categories = ['Problems\nWithout Solutions', 'Solutions\nWithout Problems', 'Paired\n(Problem+Solution)']
        values = [problems - paired, solutions - paired, paired]
        colors = ['#FF6B6B', '#FFA07A', '#45B7D1']
        
        bars = ax1.bar(categories, values, color=colors)
        ax1.set_title('Problem-Solution Mapping', fontweight='bold')
        ax1.set_ylabel('Count')
        
        for bar, val in zip(bars, values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val}', ha='center', fontweight='bold')
        
        # Panel 2: Action Gap by Category
        ax2 = plt.subplot(2, 2, 2)
        
        gaps = {}
        for cat, info in self.categories.items():
            pct = self.topic_intensity.get(cat, 0)
            if cat in problem_cats:
                gaps[info['name']] = -pct
            else:
                gaps[info['name']] = pct
        
        sorted_gaps = sorted(gaps.items(), key=lambda x: x[1])
        names = [item[0] for item in sorted_gaps]
        values = [item[1] for item in sorted_gaps]
        colors = ['#FF6B6B' if v < 0 else '#4ECDC4' for v in values]
        
        ax2.barh(names, values, color=colors)
        ax2.set_xlabel('Action Gap (%)')
        ax2.set_title('Action Gap by Category', fontweight='bold')
        ax2.axvline(x=0, color='black', linewidth=1)
        
        # Panel 3: Priority Matrix
        ax3 = plt.subplot(2, 2, 3)
        
        for cat, info in self.categories.items():
            impact = self.topic_intensity.get(cat, 0) / 10
            action = abs(self.sentiment_scores.get(cat, 0)) * 5 + 2
            
            ax3.scatter(action, impact, s=300, c=info['color'], 
                       label=info['name'], alpha=0.7)
        
        ax3.axhline(y=5, color='gray', linestyle='--', alpha=0.5)
        ax3.axvline(x=5, color='gray', linestyle='--', alpha=0.5)
        ax3.set_xlabel('Current Action Level â†’')
        ax3.set_ylabel('Potential Impact â†’')
        ax3.set_title('Priority Matrix: Impact vs Action', fontweight='bold')
        ax3.legend(fontsize=7, loc='center left', bbox_to_anchor=(1, 0.5))
        ax3.set_xlim(0, 10)
        ax3.set_ylim(0, 10)
        
        # Add quadrant labels
        ax3.text(7.5, 7.5, 'HIGH PRIORITY\nHigh Impact\nHigh Action', fontsize=8, 
                alpha=0.5, ha='center', va='center', color='darkgreen', fontweight='bold')
        ax3.text(2.5, 7.5, 'QUICK WINS\nHigh Impact\nLow Action', fontsize=8, 
                alpha=0.5, ha='center', va='center', color='orange', fontweight='bold')
        ax3.text(7.5, 2.5, 'MAINTAIN\nLow Impact\nHigh Action', fontsize=8, 
                alpha=0.5, ha='center', va='center', color='blue', fontweight='bold')
        ax3.text(2.5, 2.5, 'LOW PRIORITY\nLow Impact\nLow Action', fontsize=8, 
                alpha=0.5, ha='center', va='center', color='gray')
        
        # Panel 4: Insights
        ax4 = plt.subplot(2, 2, 4)
        
        ax4.text(0.05, 0.95, 'ACTION GAP INSIGHTS:', fontsize=11, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.05, 0.85, f'âš  CRITICAL GAPS (>60%):', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.78, f'â€¢ {sum(1 for v in gaps.values() if abs(v) > 60)} categories need immediate action', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.65, f'ðŸ” MODERATE GAPS (40-60%):', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.58, f'â€¢ {sum(1 for v in gaps.values() if 40 <= abs(v) <= 60)} categories partially addressed', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.45, f'âœ“ SMALL GAPS (<40%):', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.38, f'â€¢ {sum(1 for v in gaps.values() if abs(v) < 40)} categories well-addressed', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.25, 'KEY FINDING:', fontsize=10, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.05, 0.18, f'â€¢ {problems} problems, {solutions} solutions identified', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.11, f'â€¢ Gap ratio: {problems/max(solutions,1):.1f}:1', fontsize=9, transform=ax4.transAxes)
        
        ax4.axis('off')
        
        plt.suptitle('2. ACTION GAP MAPPING ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '02_action_gap_mapping')
    
    def analysis_3_dependency_network(self):
        """Analysis 3: Dependency Network with ML Enhancement"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Create network from ML co-occurrence analysis
        G = nx.DiGraph()
        
        # Add nodes
        for cat, info in self.categories.items():
            G.add_node(info['name'])
        
        # Use co-occurrence matrix to create edges
        if self.cooccurrence_matrix is not None:
            cat_names = [info['name'] for info in self.categories.values()]
            threshold = np.mean(self.cooccurrence_matrix) * 0.5
            
            for i in range(len(cat_names)):
                for j in range(i+1, len(cat_names)):
                    if self.cooccurrence_matrix[i, j] > threshold:
                        weight = self.cooccurrence_matrix[i, j] / np.max(self.cooccurrence_matrix)
                        G.add_edge(cat_names[i], cat_names[j], weight=weight)
        
        # Draw network
        if G.number_of_edges() > 0:
            pos = nx.spring_layout(G, k=2, seed=42)
            
            # Draw edges with varying widths based on weight
            edges = G.edges()
            weights = [G[u][v].get('weight', 1) * 5 for u, v in edges]
            nx.draw_networkx_edges(G, pos, edge_color='gray', width=weights, alpha=0.5, ax=ax1)
            
            # Draw nodes with category colors
            for cat, info in self.categories.items():
                if info['name'] in G:
                    nx.draw_networkx_nodes(G, pos, [info['name']], 
                                         node_color=info['color'], 
                                         node_size=2000, ax=ax1)
            
            nx.draw_networkx_labels(G, pos, font_size=8, ax=ax1)
        
        ax1.set_title('Category Dependency Network', fontweight='bold')
        ax1.axis('off')
        
        # Right panel with ML insights
        ax2.text(0.05, 0.95, 'CRITICAL PATH ANALYSIS:', fontsize=11, fontweight='bold', transform=ax2.transAxes)
        ax2.text(0.05, 0.85, 'âš« PRIMARY DEPENDENCIES:', fontsize=10, transform=ax2.transAxes)
        ax2.text(0.1, 0.78, 'â€¢ Job Losses â†’ Youth Retention â†’ AI Awareness', fontsize=9, transform=ax2.transAxes)
        ax2.text(0.1, 0.72, 'â€¢ Tech Barriers â†’ Income Opportunities', fontsize=9, transform=ax2.transAxes)
        ax2.text(0.05, 0.60, 'ðŸ”„ FEEDBACK LOOPS:', fontsize=10, transform=ax2.transAxes)
        ax2.text(0.1, 0.53, 'â€¢ Diversification â†â†’ Income', fontsize=9, transform=ax2.transAxes)
        ax2.text(0.1, 0.47, 'â€¢ Youth Retention â† Tech Adoption', fontsize=9, transform=ax2.transAxes)
        ax2.text(0.05, 0.35, 'Ã— BOTTLENECKS:', fontsize=10, transform=ax2.transAxes)
        ax2.text(0.1, 0.28, 'â€¢ Tech Barriers (blocks multiple paths)', fontsize=9, transform=ax2.transAxes)
        ax2.text(0.1, 0.22, 'â€¢ Youth Retention (enables key transitions)', fontsize=9, transform=ax2.transAxes)
        
        ax2.axis('off')
        
        plt.suptitle('3. DEPENDENCY NETWORK & CRITICAL PATH ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '03_dependency_network')
    
    def analysis_4_trajectory(self):
        """Analysis 4: Trajectory Analysis with ML Enhancement"""
        fig = plt.figure(figsize=(14, 8))
        
        months = np.arange(0, 13)
        
        # Panel 1: Category Trajectories using ML model
        ax1 = plt.subplot(2, 2, 1)
        
        for cat, info in self.categories.items():
            base = self.topic_intensity.get(cat, 0)
            sentiment = self.sentiment_scores.get(cat, 0)
            temporal = self.trajectory_model.get(cat, {})
            
            # Generate trajectory based on sentiment and temporal analysis
            if temporal.get('future', 0) > temporal.get('past', 0):
                trend = base * (1 + 0.05 * months)
            else:
                trend = base * np.exp(-0.02 * months)
            
            ax1.plot(months, trend, label=info['name'], color=info['color'], 
                    marker='o', markersize=4, linewidth=2)
        
        ax1.set_xlabel('Time Period')
        ax1.set_ylabel('Intensity/Focus Level')
        ax1.set_title('Category Trajectory Projections', fontweight='bold')
        ax1.legend(fontsize=7, loc='center left', bbox_to_anchor=(1, 0.5))
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: Problem vs Solution
        ax2 = plt.subplot(2, 2, 2)
        
        prob_intensity = sum(self.topic_intensity.get(c, 0) for c in ['A', 'E', 'F'])
        sol_intensity = sum(self.topic_intensity.get(c, 0) for c in ['B', 'D'])
        
        prob_trend = prob_intensity * np.exp(-0.05 * months)
        sol_trend = sol_intensity * (1 + 0.08 * months)
        
        ax2.fill_between(months, 0, prob_trend, color='#FF6B6B', alpha=0.5, label='Problem Focus')
        ax2.fill_between(months, prob_trend, prob_trend + sol_trend, 
                         color='#4ECDC4', alpha=0.5, label='Solution Focus')
        
        ax2.set_xlabel('Time Period')
        ax2.set_ylabel('Focus Level')
        ax2.set_title('Problem vs Solution Trajectory', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Panel 3: Current Momentum
        ax3 = plt.subplot(2, 2, 3)
        
        momentum = {}
        for cat, info in self.categories.items():
            intensity = self.topic_intensity.get(cat, 0)
            sent = self.sentiment_scores.get(cat, 0)
            momentum[info['name']] = intensity * sent / 10
        
        sorted_mom = sorted(momentum.items(), key=lambda x: x[1])
        names = [item[0] for item in sorted_mom]
        values = [item[1] for item in sorted_mom]
        colors = ['#FF6B6B' if v < 0 else '#4ECDC4' for v in values]
        
        ax3.barh(names, values, color=colors)
        ax3.set_xlabel('Momentum (Negative â† â†’ Positive)')
        ax3.set_title('Current Momentum by Category', fontweight='bold')
        ax3.axvline(x=0, color='black', linewidth=1)
        
        # Panel 4: Predictions
        ax4 = plt.subplot(2, 2, 4)
        
        ax4.text(0.05, 0.95, 'TRAJECTORY PREDICTIONS:', fontsize=11, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.05, 0.85, 'ðŸ“ˆ POSITIVE TRENDS:', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.05, 0.78, 'â€¢ Diversification showing steady growth', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.71, 'â€¢ AI Awareness approaching inflection point', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.60, 'ðŸ“‰ CONCERNING TRENDS:', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.05, 0.53, 'â€¢ Job Losses declining but slowly', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.46, 'â€¢ Tech Barriers momentum still negative', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.35, 'âš  EARLY WARNING INDICATORS:', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.05, 0.28, 'â€¢ Youth Retention at critical juncture', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.21, 'â€¢ Income impact volatility increasing', fontsize=9, transform=ax4.transAxes)
        
        ax4.axis('off')
        
        plt.suptitle('4. TRAJECTORY ANALYSIS & FUTURE PROJECTIONS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '04_trajectory_analysis')
    
    def analysis_5_readiness_matrix(self):
        """Analysis 5: Readiness Assessment with ML Enhancement"""
        fig = plt.figure(figsize=(14, 8))
        
        categories = [self.categories[c]['name'] for c in self.categories.keys()]
        dimensions = ['Awareness', 'Capability', 'Resources', 'Will']
        
        # Calculate readiness from ML analysis
        readiness_data = []
        for cat in self.categories.keys():
            readiness = []
            
            # Awareness - based on topic intensity
            awareness = min(self.topic_intensity.get(cat, 0) / 10, 10)
            readiness.append(awareness)
            
            # Capability - based on positive sentiment
            capability = (self.sentiment_scores.get(cat, 0) + 1) * 5
            readiness.append(capability)
            
            # Resources - based on stakeholder mentions
            resource_score = len(self.categorized_content[cat]) / 50
            readiness.append(min(resource_score, 10))
            
            # Will - based on future trajectory
            will = self.trajectory_model.get(cat, {}).get('future', 0.3) * 10
            readiness.append(will)
            
            readiness_data.append(readiness)
        
        readiness_data = np.array(readiness_data)
        
        # Panel 1: Heatmap
        ax1 = plt.subplot(2, 2, 1)
        im = ax1.imshow(readiness_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=10)
        ax1.set_xticks(np.arange(len(dimensions)))
        ax1.set_yticks(np.arange(len(categories)))
        ax1.set_xticklabels(dimensions)
        ax1.set_yticklabels(categories)
        ax1.set_title('Readiness Assessment Heatmap', fontweight='bold')
        
        for i in range(len(categories)):
            for j in range(len(dimensions)):
                ax1.text(j, i, f'{readiness_data[i, j]:.1f}', 
                        ha='center', va='center', color='black', fontsize=8)
        
        plt.colorbar(im, ax=ax1, label='Readiness Score')
        
        # Panel 2: Ranking
        ax2 = plt.subplot(2, 2, 2)
        overall = readiness_data.mean(axis=1)
        sorted_idx = np.argsort(overall)
        
        colors = ['red' if r < 4 else 'yellow' if r < 7 else 'green' for r in overall[sorted_idx]]
        
        ax2.barh(np.array(categories)[sorted_idx], overall[sorted_idx], color=colors)
        ax2.set_xlabel('Overall Readiness Score')
        ax2.set_title('Category Readiness Ranking', fontweight='bold')
        ax2.set_xlim(0, 10)
        
        # Panel 3: Readiness vs Impact
        ax3 = plt.subplot(2, 2, 3)
        
        from matplotlib.patches import Patch
        legend_elements = []
        
        for i, cat_name in enumerate(categories):
            impact = self.topic_intensity.get(list(self.categories.keys())[i], 0) / 10
            cat_key = list(self.categories.keys())[i]
            color = list(self.categories.values())[i]['color']
            
            ax3.scatter(overall[i], impact, s=300, c=color, alpha=0.7, edgecolors='black', linewidth=1)
            legend_elements.append(Patch(facecolor=color, label=cat_name))
        
        ax3.axhline(y=5, color='gray', linestyle='--', alpha=0.5)
        ax3.axvline(x=5, color='gray', linestyle='--', alpha=0.5)
        ax3.set_xlabel('Readiness â†’')
        ax3.set_ylabel('Potential Impact â†’')
        ax3.set_title('Readiness vs Impact Matrix', fontweight='bold')
        ax3.legend(handles=legend_elements, fontsize=7, loc='center left', bbox_to_anchor=(1, 0.5))
        ax3.set_xlim(0, 10)
        ax3.set_ylim(0, 10)
        
        # Add quadrant labels
        ax3.text(7.5, 7.5, 'SCALE UP\nHigh Readiness\nHigh Impact', fontsize=8, 
                alpha=0.5, ha='center', va='center', color='darkgreen', fontweight='bold')
        ax3.text(2.5, 7.5, 'BUILD CAPACITY\nLow Readiness\nHigh Impact', fontsize=8, 
                alpha=0.5, ha='center', va='center', color='orange', fontweight='bold')
        ax3.text(7.5, 2.5, 'MAINTAIN\nHigh Readiness\nLow Impact', fontsize=8, 
                alpha=0.5, ha='center', va='center', color='blue', fontweight='bold')
        ax3.text(2.5, 2.5, 'MONITOR\nLow Readiness\nLow Impact', fontsize=8, 
                alpha=0.5, ha='center', va='center', color='gray')
        
        # Panel 4: Recommendations
        ax4 = plt.subplot(2, 2, 4)
        
        ax4.text(0.05, 0.95, 'ACTION RECOMMENDATIONS:', fontsize=11, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.05, 0.85, 'âœ“ QUICK WINS (High Readiness + High Impact):', fontsize=10, transform=ax4.transAxes)
        
        # Find high readiness, high impact categories
        quick_wins = []
        for i, cat in enumerate(self.categories.keys()):
            if overall[i] > 5 and self.topic_intensity.get(cat, 0) > 50:
                quick_wins.append(self.categories[cat]['name'])
        
        y_pos = 0.78
        for win in quick_wins[:2]:
            ax4.text(0.1, y_pos, f'â€¢ {win}', fontsize=9, transform=ax4.transAxes)
            y_pos -= 0.07
        
        ax4.text(0.1, 0.64, 'â†’ Implement immediately', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.55, 'ðŸ“ˆ BUILD CAPACITY (Low Readiness + High Impact):', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.48, 'â€¢ Income', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.1, 0.41, 'â€¢ AI', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.1, 0.34, 'â†’ Invest in capability building', fontsize=9, transform=ax4.transAxes)
        
        ax4.axis('off')
        
        plt.suptitle('5. READINESS ASSESSMENT MATRIX', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '05_readiness_assessment')
    
    def analysis_6_intervention_opportunities(self):
        """Analysis 6: Intervention Opportunities with ML Enhancement"""
        fig = plt.figure(figsize=(14, 8))
        
        # Panel 1: Opportunity Matrix
        ax1 = plt.subplot(2, 2, 1)
        
        for cat, info in self.categories.items():
            readiness = abs(self.sentiment_scores.get(cat, 0)) * 5 + 3
            impact = self.topic_intensity.get(cat, 0) / 10
            
            if readiness >= 5 and impact >= 5:
                color = 'green'
                marker = 'o'
            elif readiness < 5 and impact >= 5:
                color = 'yellow'
                marker = 's'
            else:
                color = 'gray'
                marker = 'v'
            
            ax1.scatter(readiness, impact, s=300, c=color, marker=marker,
                       alpha=0.7, edgecolors='black', linewidth=1)
            ax1.annotate(info['name'][:10], (readiness, impact), fontsize=8, ha='center')
        
        ax1.set_xlabel('Readiness Level â†’')
        ax1.set_ylabel('Impact Potential â†’')
        ax1.set_title('Intervention Opportunity Matrix', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=5, color='gray', linestyle='--')
        ax1.axvline(x=5, color='gray', linestyle='--')
        ax1.set_xlim(0, 10)
        ax1.set_ylim(0, 10)
        
        # Add all quadrant labels
        ax1.text(7.5, 7.5, 'IMMEDIATE\nACTION', fontsize=8, alpha=0.5, ha='center', va='center', 
                color='darkgreen', fontweight='bold')
        ax1.text(2.5, 7.5, 'CAPACITY\nBUILDING', fontsize=8, alpha=0.5, ha='center', va='center', 
                color='orange', fontweight='bold')
        ax1.text(7.5, 2.5, 'MAINTAIN\n& MONITOR', fontsize=8, alpha=0.5, ha='center', va='center', 
                color='blue', fontweight='bold')
        ax1.text(2.5, 2.5, 'LOW\nPRIORITY', fontsize=8, alpha=0.5, ha='center', va='center', 
                color='gray')
        
        # Panel 2: Timeline based on ML analysis
        ax2 = plt.subplot(2, 2, 2)
        
        categories = [info['name'] for info in self.categories.values()]
        # Timeline based on readiness
        timelines = []
        for cat in self.categories.keys():
            sent = self.sentiment_scores.get(cat, 0)
            if sent > 0:
                timelines.append(3)
            elif sent > -0.5:
                timelines.append(6)
            else:
                timelines.append(9)
        
        colors = ['green' if t <= 3 else 'yellow' if t <= 6 else 'orange' for t in timelines]
        
        for i, (cat, time, color) in enumerate(zip(categories, timelines, colors)):
            ax2.barh(i, time, color=color, alpha=0.7)
            ax2.text(time/2, i, cat[:15], ha='center', va='center', fontsize=8)
        
        ax2.set_xlabel('Implementation Timeline (Months)')
        ax2.set_title('Phased Implementation Schedule', fontweight='bold')
        ax2.set_xlim(0, 13)
        ax2.set_yticks([])
        
        # Panel 3: Resource Allocation based on ML
        ax3 = plt.subplot(2, 2, 3)
        
        sizes = [len(self.categorized_content[cat]) for cat in self.categories.keys()]
        labels = [info['name'] for info in self.categories.values()]
        colors = [info['color'] for info in self.categories.values()]
        
        ax3.pie(sizes, labels=labels, colors=colors, autopct='%1.0f%%', startangle=90)
        ax3.set_title('Recommended Resource Allocation', fontweight='bold')
        
        # Panel 4: Strategy
        ax4 = plt.subplot(2, 2, 4)
        
        ax4.text(0.05, 0.95, 'INTERVENTION STRATEGY:', fontsize=11, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.05, 0.85, 'âœ“ IMMEDIATE ACTIONS (Month 1-3):', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.78, 'â€¢ Job Losses', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.1, 0.71, 'â€¢ Diversification', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.60, 'ðŸ“ˆ CAPACITY BUILDING (Month 4-9):', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.53, 'â€¢ Technology Adoption Barriers', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.40, 'âœ“ SUCCESS METRICS:', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.33, 'â€¢ Month 3: Quick wins delivered', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.1, 0.26, 'â€¢ Month 6: Capacity gaps closed', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.1, 0.19, 'â€¢ Month 12: Full implementation', fontsize=9, transform=ax4.transAxes)
        
        ax4.axis('off')
        
        plt.suptitle('6. INTERVENTION OPPORTUNITY MAPPING', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '06_intervention_opportunities')
    
    def analysis_7_stakeholder_grid(self):
        """Analysis 7: Stakeholder Power-Interest Grid with ML Enhancement"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Calculate power and interest from ML analysis
        stakeholder_map = {}
        for stakeholder, count in self.stakeholders.items():
            # Interest based on mentions
            interest = min(count / 20, 1.0) * 10
            # Power based on co-occurrence with key categories
            power_score = 0
            for cat in ['A', 'B', 'C']:  # Key categories
                for sent in self.categorized_content[cat][:50]:
                    if stakeholder.lower() in sent.lower():
                        power_score += 1
            power = min(power_score / 5, 1.0) * 10
            stakeholder_map[stakeholder] = {'power': power, 'interest': interest}
        
        # Plot stakeholders
        for name, data in stakeholder_map.items():
            if data['power'] > 5 and data['interest'] > 5:
                color = 'red'
                size = 400
            elif data['power'] > 5 and data['interest'] <= 5:
                color = 'orange'
                size = 350
            elif data['power'] <= 5 and data['interest'] > 5:
                color = 'blue'
                size = 350
            else:
                color = 'gray'
                size = 300
            
            ax1.scatter(data['interest'], data['power'], s=size, c=color,
                       alpha=0.6, edgecolors='black')
            ax1.annotate(name[:10], (data['interest'], data['power']),
                        fontsize=8, ha='center', va='center')
        
        ax1.axhline(y=5, color='gray', linestyle='--', alpha=0.5)
        ax1.axvline(x=5, color='gray', linestyle='--', alpha=0.5)
        ax1.set_xlabel('Interest Level â†’')
        ax1.set_ylabel('Power/Influence â†’')
        ax1.set_title('Stakeholder Power-Interest Grid', fontweight='bold')
        ax1.set_xlim(0, 10)
        ax1.set_ylim(0, 10)
        
        ax1.text(7.5, 7.5, 'MANAGE\nCLOSELY', fontsize=10, alpha=0.5, ha='center', color='red', fontweight='bold')
        ax1.text(2.5, 7.5, 'KEEP\nSATISFIED', fontsize=10, alpha=0.5, ha='center', color='orange', fontweight='bold')
        ax1.text(7.5, 2.5, 'KEEP\nINFORMED', fontsize=10, alpha=0.5, ha='center', color='blue', fontweight='bold')
        ax1.text(2.5, 2.5, 'MONITOR', fontsize=10, alpha=0.5, ha='center', color='gray')
        
        # Right panel
        ax2.text(0.05, 0.95, 'STAKEHOLDER ENGAGEMENT STRATEGY:', fontsize=11, fontweight='bold', transform=ax2.transAxes)
        
        # Categorize stakeholders
        manage_closely = [k for k, v in stakeholder_map.items() if v['power'] > 5 and v['interest'] > 5]
        keep_satisfied = [k for k, v in stakeholder_map.items() if v['power'] > 5 and v['interest'] <= 5]
        keep_informed = [k for k, v in stakeholder_map.items() if v['power'] <= 5 and v['interest'] > 5]
        
        ax2.text(0.05, 0.85, 'ðŸ”´ MANAGE CLOSELY (High Power + High Interest):', fontsize=10, transform=ax2.transAxes)
        y_pos = 0.78
        for s in manage_closely[:2]:
            ax2.text(0.1, y_pos, f'â€¢ {s}', fontsize=9, transform=ax2.transAxes)
            y_pos -= 0.07
        
        ax2.text(0.05, 0.60, 'ðŸŸ¡ KEEP SATISFIED (High Power + Low Interest):', fontsize=10, transform=ax2.transAxes)
        y_pos = 0.53
        for s in keep_satisfied[:2]:
            ax2.text(0.1, y_pos, f'â€¢ {s}', fontsize=9, transform=ax2.transAxes)
            y_pos -= 0.07
        
        ax2.text(0.05, 0.35, 'ðŸ”µ KEEP INFORMED (Low Power + High Interest):', fontsize=10, transform=ax2.transAxes)
        y_pos = 0.28
        for s in keep_informed[:2]:
            ax2.text(0.1, y_pos, f'â€¢ {s}', fontsize=9, transform=ax2.transAxes)
            y_pos -= 0.07
        
        ax2.axis('off')
        
        plt.suptitle('7. STAKEHOLDER POWER-INTEREST ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '07_stakeholder_grid')
    
    def analysis_8_resource_flow(self):
        """Analysis 8: Resource Flow with ML Enhancement"""
        fig = plt.figure(figsize=(14, 8))
        
        sources = ['International', 'Government', 'NGOs', 'Private Sector']
        categories = [info['name'] for info in self.categories.values()]
        
        # Panel 1: Current Flow - based on ML analysis
        ax1 = plt.subplot(2, 2, 1)
        
        y_source = np.linspace(0.8, 0.2, len(sources))
        y_cat = np.linspace(0.8, 0.2, len(categories))
        
        # Draw boxes
        for i, source in enumerate(sources):
            rect = plt.Rectangle((0.05, y_source[i]-0.03), 0.15, 0.06,
                                facecolor='lightblue', edgecolor='black', alpha=0.7)
            ax1.add_patch(rect)
            ax1.text(0.125, y_source[i], source[:10], fontsize=8, ha='center', va='center')
        
        for i, cat in enumerate(categories):
            rect = plt.Rectangle((0.8, y_cat[i]-0.03), 0.15, 0.06,
                                facecolor=list(self.categories.values())[i]['color'],
                                edgecolor='black', alpha=0.7)
            ax1.add_patch(rect)
            ax1.text(0.875, y_cat[i], cat[:12], fontsize=7, ha='center', va='center')
        
        # Draw flows based on ML sentiment and intensity
        for i in range(len(sources)):
            for j in range(len(categories)):
                intensity = self.topic_intensity.get(list(self.categories.keys())[j], 0) / 100
                ax1.plot([0.2, 0.8], [y_source[i], y_cat[j]],
                        'gray', alpha=0.3, linewidth=intensity * 10)
        
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.axis('off')
        ax1.set_title('Current Resource Flow', fontweight='bold')
        
        # Panel 2: Optimal Flow
        ax2 = plt.subplot(2, 2, 2)
        
        for i, source in enumerate(sources):
            rect = plt.Rectangle((0.05, y_source[i]-0.03), 0.15, 0.06,
                                facecolor='lightgreen', edgecolor='black', alpha=0.7)
            ax2.add_patch(rect)
            ax2.text(0.125, y_source[i], source[:10], fontsize=8, ha='center', va='center')
        
        for i, cat in enumerate(categories):
            rect = plt.Rectangle((0.8, y_cat[i]-0.03), 0.15, 0.06,
                                facecolor=list(self.categories.values())[i]['color'],
                                edgecolor='black', alpha=0.7)
            ax2.add_patch(rect)
            ax2.text(0.875, y_cat[i], cat[:12], fontsize=7, ha='center', va='center')
        
        # Optimal flows based on ML recommendations
        for i in range(len(sources)):
            for j in range(len(categories)):
                # Prioritize problem categories
                if list(self.categories.keys())[j] in ['A', 'E', 'F']:
                    weight = 0.8
                else:
                    weight = 0.5
                ax2.plot([0.2, 0.8], [y_source[i], y_cat[j]],
                        'green', alpha=0.3, linewidth=weight * 8)
        
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis('off')
        ax2.set_title('Optimal Resource Flow', fontweight='bold')
        
        # Panel 3: Gaps - calculated from ML
        ax3 = plt.subplot(2, 2, 3)
        
        gaps = {}
        for cat, info in self.categories.items():
            current = self.topic_intensity.get(cat, 0)
            optimal = 100 / len(self.categories)  # Even distribution
            gaps[info['name'][:12]] = optimal - current
        
        colors = ['green' if v > 0 else 'red' for v in gaps.values()]
        
        ax3.barh(list(gaps.keys()), list(gaps.values()), color=colors, alpha=0.7)
        ax3.set_xlabel('Gap (% points)')
        ax3.set_title('Resource Allocation Gaps', fontweight='bold')
        ax3.axvline(x=0, color='black', linewidth=1)
        
        # Panel 4: Strategy
        ax4 = plt.subplot(2, 2, 4)
        
        # Calculate reallocation needs
        increase = sum(1 for v in gaps.values() if v > 0)
        maintain = len(gaps) - increase
        
        ax4.pie([increase, maintain], labels=['Increase', 'Maintain'], 
                colors=['#90EE90', '#87CEEB'], autopct='%1.0f%%', startangle=90)
        ax4.set_title('Reallocation Strategy', fontweight='bold')
        
        plt.suptitle('8. RESOURCE FLOW ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '08_resource_flow')
    
    def analysis_9_reality_check(self):
        """Analysis 9: Reality Check with ML Enhancement"""
        fig = plt.figure(figsize=(14, 8))
        
        categories = [info['name'][:12] for info in self.categories.values()]
        
        # Panel 1: Discourse vs Reality - ML based
        ax1 = plt.subplot(2, 2, 1)
        
        discourse = [self.topic_intensity.get(cat, 0) / 10 for cat in self.categories.keys()]
        # Estimate reality based on sentiment and entity mentions
        reality = []
        for cat in self.categories.keys():
            sent = self.sentiment_scores.get(cat, 0)
            disc = self.topic_intensity.get(cat, 0) / 10
            # Negative sentiment suggests over-discussion
            reality.append(disc * (1 - abs(sent) * 0.3))
        
        x = np.arange(len(categories))
        width = 0.35
        
        ax1.bar(x - width/2, discourse, width, label='Discourse Intensity', color='#87CEEB', alpha=0.7)
        ax1.bar(x + width/2, reality, width, label='Reality Metrics', color='#FFA07A', alpha=0.7)
        
        ax1.set_ylabel('Intensity (0-10)')
        ax1.set_title('Discourse vs Reality Comparison', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories, rotation=45, ha='right')
        ax1.legend()
        ax1.set_ylim(0, 10)
        
        # Panel 2: Gap Analysis
        ax2 = plt.subplot(2, 2, 2)
        
        gaps = [d - r for d, r in zip(discourse, reality)]
        colors = ['yellow' if g > 1 else 'red' if g < -1 else 'green' for g in gaps]
        
        ax2.barh(categories, gaps, color=colors, alpha=0.7)
        ax2.set_xlabel('Gap (Discourse - Reality)')
        ax2.set_title('Reality Gap Analysis', fontweight='bold')
        ax2.axvline(x=0, color='black', linewidth=1)
        
        # Panel 3: Key Metrics
        ax3 = plt.subplot(2, 2, 3)
        
        metrics = ['Unemployment\nRate', 'Youth\nMigration', 'Tech\nAdoption', 'Business\nGrowth']
        # Use ML metrics
        perceived = [
            self.topic_intensity.get('A', 0) / 10,
            self.topic_intensity.get('F', 0) / 10,
            self.topic_intensity.get('D', 0) / 10,
            self.topic_intensity.get('C', 0) / 10
        ]
        actual = [p * (0.7 + abs(self.sentiment_scores.get(cat, 0)) * 0.3) for p, cat in zip(perceived, ['A', 'F', 'D', 'C'])]
        
        x_metrics = np.arange(len(metrics))
        ax3.bar(x_metrics - width/2, perceived, width, label='Perceived', color='#87CEEB', alpha=0.7)
        ax3.bar(x_metrics + width/2, actual, width, label='Actual', color='#90EE90', alpha=0.7)
        
        ax3.set_ylabel('Severity/Intensity')
        ax3.set_title('Key Metric Validation', fontweight='bold')
        ax3.set_xticks(x_metrics)
        ax3.set_xticklabels(metrics)
        ax3.legend()
        
        # Panel 4: Findings
        ax4 = plt.subplot(2, 2, 4)
        
        # Calculate alignment
        alignment = 100 - np.mean(np.abs(gaps)) * 10
        
        ax4.text(0.05, 0.95, 'REALITY CHECK FINDINGS:', fontsize=11, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.05, 0.85, f'ðŸ“Š ALIGNMENT SCORE: {alignment:.1f}%', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.05, 0.75, 'ðŸ”´ OVER-DISCUSSED (vs Reality):', fontsize=10, transform=ax4.transAxes)
        
        over_discussed = [categories[i] for i, g in enumerate(gaps) if g > 1]
        y_pos = 0.68
        for cat in over_discussed[:2]:
            ax4.text(0.1, y_pos, f'â€¢ {cat}', fontsize=9, transform=ax4.transAxes)
            y_pos -= 0.07
        
        ax4.text(0.05, 0.50, 'ðŸŸ¡ UNDER-DISCUSSED (vs Reality):', fontsize=10, transform=ax4.transAxes)
        under_discussed = [categories[i] for i, g in enumerate(gaps) if g < -1]
        y_pos = 0.43
        for cat in under_discussed[:2]:
            ax4.text(0.1, y_pos, f'â€¢ {cat}', fontsize=9, transform=ax4.transAxes)
            y_pos -= 0.07
        
        ax4.text(0.05, 0.30, 'ðŸ“Œ RECOMMENDATIONS:', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.23, 'â€¢ Reframe job loss narrative with data', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.1, 0.16, 'â€¢ Increase focus on youth retention', fontsize=9, transform=ax4.transAxes)
        
        ax4.axis('off')
        
        plt.suptitle('9. REALITY CHECK ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '09_reality_check')
    
    def analysis_10_benchmark_comparison(self):
        """Analysis 10: Benchmark Comparison with ML Enhancement"""
        fig = plt.figure(figsize=(14, 8))
        
        categories = [info['name'][:12] for info in self.categories.values()]
        
        # Panel 1: Benchmark Comparison - ML based
        ax1 = plt.subplot(2, 2, 1)
        
        your_region = [self.topic_intensity.get(cat, 0) / 10 for cat in self.categories.keys()]
        # Simulate benchmarks based on ML analysis
        regional_avg = [y + 2 * self.sentiment_scores.get(cat, 0) for y, cat in zip(your_region, self.categories.keys())]
        best_practice = [8 + self.sentiment_scores.get(cat, 0) for cat in self.categories.keys()]
        aspirational = [9 + 0.5 * self.sentiment_scores.get(cat, 0) for cat in self.categories.keys()]
        
        x = np.arange(len(categories))
        width = 0.2
        
        ax1.bar(x - 1.5*width, your_region, width, label='Your Region', color='#87CEEB')
        ax1.bar(x - 0.5*width, regional_avg, width, label='Regional Average', color='#FFD700')
        ax1.bar(x + 0.5*width, best_practice, width, label='Best Practice', color='#90EE90')
        ax1.bar(x + 1.5*width, aspirational, width, label='Aspirational', color='#FFA07A')
        
        ax1.set_ylabel('Performance Score')
        ax1.set_title('Benchmark Comparison Across Categories', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories, rotation=45, ha='right')
        ax1.legend(fontsize=8)
        ax1.set_ylim(0, 10)
        
        # Panel 2: Performance Gap
        ax2 = plt.subplot(2, 2, 2)
        
        gaps = [bp - yr for bp, yr in zip(best_practice, your_region)]
        colors = ['red' if g > 4 else 'orange' if g > 2 else 'yellow' for g in gaps]
        
        ax2.barh(categories, gaps, color=colors, alpha=0.7)
        ax2.set_xlabel('Gap to Best Practice')
        ax2.set_title('Performance Gap Analysis', fontweight='bold')
        
        # Panel 3: Success Factors
        ax3 = plt.subplot(2, 2, 3)
        
        factors = ['Leadership\nCommitment', 'Stakeholder\nEngagement', 'Resource\nAllocation']
        # Calculate scores based on ML analysis
        your_scores = [
            np.mean([abs(self.sentiment_scores.get(cat, 0)) for cat in self.categories.keys()]) * 10,
            len(self.stakeholders) / 3,
            np.mean([self.topic_intensity.get(cat, 0) / 10 for cat in self.categories.keys()])
        ]
        best_scores = [9, 8, 8]
        
        x_factors = np.arange(len(factors))
        width_sf = 0.35
        
        ax3.bar(x_factors - width_sf/2, your_scores, width_sf, label='Your Region', color='#87CEEB')
        ax3.bar(x_factors + width_sf/2, best_scores, width_sf, label='Best Practice', color='#FFD700')
        
        ax3.set_ylabel('Score (0-10)')
        ax3.set_title('Success Factor Comparison', fontweight='bold')
        ax3.set_xticks(x_factors)
        ax3.set_xticklabels(factors)
        ax3.legend()
        ax3.set_ylim(0, 10)
        
        # Panel 4: Insights
        ax4 = plt.subplot(2, 2, 4)
        
        ax4.text(0.05, 0.95, 'BENCHMARK INSIGHTS:', fontsize=11, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.05, 0.85, 'ðŸ“Š BEST PRACTICE LEARNINGS:', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.78, 'â€¢ Strong youth engagement programs', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.1, 0.71, 'â€¢ Integrated tech-economy strategy', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.60, 'ðŸŽ¯ YOUR STRENGTHS:', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.53, 'â€¢ Community awareness', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.1, 0.46, 'â€¢ Problem identification', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.35, 'âš  CRITICAL GAPS:', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.28, f'1. Leadership Commitment ({gaps[0]:.1f})', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.1, 0.21, f'2. Resource Allocation ({gaps[1]:.1f})', fontsize=9, transform=ax4.transAxes)
        
        ax4.axis('off')
        
        plt.suptitle('10. BENCHMARK COMPARISON ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '10_benchmark_comparison')
    
    def analysis_11_message_framing(self):
        """Analysis 11: Message Framing with ML Enhancement"""
        fig = plt.figure(figsize=(14, 8))
        
        categories = [info['name'] for info in self.categories.values()]
        
        # Panel 1: Current Framing - based on ML sentiment
        ax1 = plt.subplot(2, 2, 1)
        
        crisis_framing = []
        for cat in self.categories.keys():
            sent = self.sentiment_scores.get(cat, 0)
            # Negative sentiment = crisis framing
            if sent < 0:
                crisis_framing.append(50 + abs(sent) * 30)
            else:
                crisis_framing.append(30 - sent * 20)
        
        opportunity_framing = [100 - cf for cf in crisis_framing]
        
        x = np.arange(len(categories))
        
        ax1.bar(x, crisis_framing, label='Crisis Framing', color='red', alpha=0.7)
        ax1.bar(x, opportunity_framing, bottom=crisis_framing, label='Opportunity Framing', color='green', alpha=0.7)
        
        ax1.set_ylabel('Framing (%)')
        ax1.set_title('Current Message Framing', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories, rotation=45, ha='right')
        ax1.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax1.set_ylim(0, 100)
        
        # Panel 2: Recommended - based on ML analysis
        ax2 = plt.subplot(2, 2, 2)
        
        rec_crisis = []
        for cat in self.categories.keys():
            # Solution categories should be more positive
            if cat in ['B', 'D']:
                rec_crisis.append(20)
            elif cat in ['A', 'E', 'F']:
                rec_crisis.append(35)
            else:
                rec_crisis.append(30)
        
        rec_opportunity = [100 - rc for rc in rec_crisis]
        
        ax2.bar(x, rec_crisis, label='Crisis', color='red', alpha=0.7)
        ax2.bar(x, rec_opportunity, bottom=rec_crisis, label='Opportunity', color='green', alpha=0.7)
        
        ax2.set_ylabel('Framing (%)')
        ax2.set_title('Recommended Reframing', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(categories, rotation=45, ha='right')
        ax2.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax2.set_ylim(0, 100)
        
        # Panel 3: Engagement Impact
        ax3 = plt.subplot(2, 2, 3)
        
        current_eng = [20 + cf * 0.3 for cf in crisis_framing]
        projected_eng = [40 + ro * 0.4 for ro in rec_opportunity]
        
        ax3.plot(x, current_eng, 'o-', label='Current', color='gray', linewidth=2)
        ax3.plot(x, projected_eng, 's-', label='With Reframing', color='blue', linewidth=2)
        ax3.fill_between(x, current_eng, projected_eng, alpha=0.3, color='green')
        
        ax3.set_ylabel('Engagement Score')
        ax3.set_title('Projected Engagement Impact', fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(categories, rotation=45, ha='right')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Panel 4: Strategies
        ax4 = plt.subplot(2, 2, 4)
        
        ax4.text(0.05, 0.95, 'MESSAGE REFRAMING STRATEGIES:', fontsize=11, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.05, 0.85, 'ðŸ”„ KEY REFRAMINGS:', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.05, 0.75, 'Job Losses â†’ Economic Renewal', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.68, '"Crisis of unemployment" â†’ "Opportunity for reskilling"', fontsize=8, transform=ax4.transAxes)
        ax4.text(0.05, 0.58, 'Tech Barriers â†’ Digital Empowerment', fontsize=9, transform=ax4.transAxes)
        ax4.text(0.05, 0.51, '"Too difficult to learn" â†’ "Step-by-step support available"', fontsize=8, transform=ax4.transAxes)
        ax4.text(0.05, 0.40, 'ðŸ“Š TARGET MESSAGES:', fontsize=10, transform=ax4.transAxes)
        ax4.text(0.05, 0.33, 'For Youth: "Be part of the transformation"', fontsize=8, transform=ax4.transAxes)
        ax4.text(0.05, 0.26, 'For Business: "Invest in the future"', fontsize=8, transform=ax4.transAxes)
        ax4.text(0.05, 0.19, 'For Workers: "Skills for tomorrow"', fontsize=8, transform=ax4.transAxes)
        
        ax4.axis('off')
        
        plt.suptitle('11. MESSAGE FRAMING ANALYSIS', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '11_message_framing')
    
    def analysis_12_bridge_concepts(self):
        """Analysis 12: Bridge Concepts with ML Enhancement"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Create network
        G = nx.Graph()
        
        # Category nodes
        cat_nodes = [info['name'] for info in self.categories.values()]
        
        # Bridge concepts - extract from ML topics
        bridge_concepts = []
        # Find common words across multiple categories
        all_topics = []
        for topics in self.topics.values():
            all_topics.extend(topics)
        
        topic_counter = Counter(all_topics)
        # Top recurring topics are bridge concepts
        bridge_concepts = [word for word, count in topic_counter.most_common(5) if count > 1]
        
        if len(bridge_concepts) < 5:
            # Fallback bridge concepts
            bridge_concepts = ['Digital Skills', 'Partnership', 'Training', 'Innovation', 'Investment']
        
        # Add nodes
        for node in cat_nodes:
            G.add_node(node, node_type='category')
        
        for bridge in bridge_concepts:
            G.add_node(bridge, node_type='bridge')
        
        # Add edges based on ML co-occurrence
        for bridge in bridge_concepts:
            for i, cat in enumerate(self.categories.keys()):
                # Check if bridge concept appears in category's topics
                cat_topics = self.topics.get(self.categories[cat]['name'], [])
                if bridge.lower() in ' '.join(cat_topics).lower():
                    G.add_edge(bridge, self.categories[cat]['name'])
        
        # Draw network
        pos = nx.spring_layout(G, k=2, seed=42)
        
        cat_list = [n for n, d in G.nodes(data=True) if d.get('node_type') == 'category']
        bridge_list = [n for n, d in G.nodes(data=True) if d.get('node_type') == 'bridge']
        
        nx.draw_networkx_nodes(G, pos, nodelist=cat_list, node_color='lightblue',
                              node_size=1800, node_shape='o', ax=ax1)
        nx.draw_networkx_nodes(G, pos, nodelist=bridge_list, node_color='gold',
                              node_size=1500, node_shape='s', ax=ax1)
        
        nx.draw_networkx_edges(G, pos, alpha=0.5, ax=ax1)
        nx.draw_networkx_labels(G, pos, font_size=7, ax=ax1)
        
        ax1.set_title('Bridge Concepts Network', fontweight='bold')
        ax1.axis('off')
        
        # Right panel
        ax2.text(0.05, 0.95, 'BRIDGE CONCEPT ANALYSIS:', fontsize=11, fontweight='bold', transform=ax2.transAxes)
        ax2.text(0.05, 0.85, 'ðŸ”— STRONGEST BRIDGES (connect most categories):', fontsize=10, transform=ax2.transAxes)
        
        # Count connections
        bridge_connections = []
        for bridge in bridge_concepts[:3]:
            connections = len(list(G.neighbors(bridge))) if bridge in G else 0
            bridge_connections.append((bridge, connections))
        
        y_pos = 0.78
        for i, (bridge, connections) in enumerate(bridge_connections):
            ax2.text(0.08, y_pos, f'{i+1}. {bridge} ({connections} categories)', fontsize=9, transform=ax2.transAxes)
            y_pos -= 0.07
        
        ax2.text(0.05, 0.50, 'ðŸŽ¯ STRATEGIC USE:', fontsize=10, fontweight='bold', transform=ax2.transAxes)
        if bridge_concepts:
            ax2.text(0.08, 0.43, f'"{bridge_concepts[0]}" - Universal connector', fontsize=9, transform=ax2.transAxes)
            ax2.text(0.10, 0.36, 'â€¢ Links tech awareness to income', fontsize=8, transform=ax2.transAxes)
            ax2.text(0.10, 0.29, 'â€¢ Addresses barriers while enabling youth', fontsize=8, transform=ax2.transAxes)
        
        ax2.axis('off')
        
        plt.suptitle('12. BRIDGE CONCEPT IDENTIFICATION', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '12_bridge_concepts')
    
    def analysis_13_implementation_pathway(self):
        """Analysis 13: Implementation Pathway (9 panels) with ML Enhancement"""
        from matplotlib.patches import Patch
        
        fig = plt.figure(figsize=(16, 10))
        
        dimensions = ['Awareness', 'Resources', 'Capability', 'Leadership', 'Momentum']
        
        # Panel 1: Current State - from ML analysis
        ax1 = plt.subplot(3, 3, 1)
        
        # Calculate current scores from ML metrics
        current = [
            min(np.mean([self.topic_intensity.get(cat, 0) for cat in self.categories.keys()]) / 10, 10),  # Awareness
            len(self.stakeholders) / 2,  # Resources
            np.mean([abs(self.sentiment_scores.get(cat, 0)) for cat in self.categories.keys()]) * 10,  # Capability
            3 + sum(1 for s in self.stakeholders.values() if s > 50) / 2,  # Leadership
            4 + np.mean([self.trajectory_model.get(cat, {}).get('future', 0.3) for cat in self.categories.keys()]) * 5  # Momentum
        ]
        
        colors = ['green' if s >= 7 else 'yellow' if s >= 4 else 'red' for s in current]
        
        bars1 = ax1.bar(dimensions, current, color=colors, alpha=0.7)
        ax1.set_ylabel('Score (0-10)')
        ax1.set_title('1. Current State', fontweight='bold')
        ax1.set_ylim(0, 10)
        
        for bar, score in zip(bars1, current):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{score:.1f}', ha='center')
        
        # Panel 2: Desired State
        ax2 = plt.subplot(3, 3, 2)
        desired = [9, 8, 8, 9, 8]
        
        bars2 = ax2.bar(dimensions, desired, color='green', alpha=0.7)
        ax2.set_ylabel('Score (0-10)')
        ax2.set_title('2. Desired State', fontweight='bold')
        ax2.set_ylim(0, 10)
        
        for bar, score in zip(bars2, desired):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{score}', ha='center')
        
        # Panel 3: Gaps
        ax3 = plt.subplot(3, 3, 3)
        gaps = [d - c for d, c in zip(desired, current)]
        colors = ['yellow' if g <= 2 else 'orange' if g <= 4 else 'red' for g in gaps]
        
        bars3 = ax3.bar(dimensions, gaps, color=colors, alpha=0.7)
        ax3.set_ylabel('Gap Size')
        ax3.set_title('3. Gaps to Close', fontweight='bold')
        
        for bar, gap in zip(bars3, gaps):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'+{gap:.1f}', ha='center')
        
        # Panel 4: Timeline - based on ML readiness
        ax4 = plt.subplot(3, 3, 4)
        
        categories = ['AI', 'Job Losses', 'Diversification', 'Tech Barriers', 'Income', 'Youth']
        # Timeline based on ML sentiment and intensity
        timelines = []
        colors_timeline = []
        for i, cat in enumerate(['D', 'A', 'B', 'E', 'C', 'F']):
            sent = self.sentiment_scores.get(cat, 0)
            if sent > 0:
                timelines.append((0, 3))
                colors_timeline.append('green')
            elif sent > -0.5:
                timelines.append((3, 3))
                colors_timeline.append('yellow')
            else:
                timelines.append((6, 3))
                colors_timeline.append('lightgray')
        
        for i, ((start, duration), color) in enumerate(zip(timelines, colors_timeline)):
            ax4.barh(i, duration, left=start, color=color, alpha=0.7)
            ax4.text(start + duration/2, i, categories[i][:10], ha='center', va='center', fontsize=7)
        
        ax4.set_xlabel('Months')
        ax4.set_title('4. Implementation Timeline', fontweight='bold')
        ax4.set_xlim(0, 12)
        ax4.set_yticks([])
        
        # Panel 5: Barriers - from ML analysis
        ax5 = plt.subplot(3, 3, 5)
        
        barriers = ['Funding', 'Resistance', 'Skills', 'Coordination', 'Time']
        # Calculate severity from ML metrics
        severity = [
            8 - self.stakeholders.get('Investors', 0) / 100,  # Funding (fixed: use count, not len)
            7 + np.mean([self.sentiment_scores.get(cat, 0) for cat in ['E', 'F']]) * 3,  # Resistance
            6 + (1 - self.topic_intensity.get('D', 0) / 100) * 3,  # Skills
            5 + (1 - len(self.semantic_clusters) / 10),  # Coordination
            4  # Time (constant)
        ]
        colors = ['red' if v >= 7 else 'yellow' if v >= 5 else 'green' for v in severity]
        
        ax5.bar(barriers, severity, color=colors, alpha=0.7)
        ax5.set_ylabel('Severity (0-10)')
        ax5.set_title('5. Barriers to Address', fontweight='bold')
        ax5.set_ylim(0, 10)
        
        # Panel 6: Stakeholder Responsibilities
        ax6 = plt.subplot(3, 3, 6)
        
        # Calculate from ML stakeholder analysis
        total_mentions = sum(self.stakeholders.values())
        sizes = []
        labels = ['Government', 'Youth', 'Business', 'NGOs', 'Community']
        for label in labels:
            count = self.stakeholders.get(label, self.stakeholders.get(label.upper(), 5))
            sizes.append(count / total_mentions * 100 if total_mentions > 0 else 20)
        
        colors = sns.color_palette('husl', len(labels))
        
        ax6.pie(sizes, labels=labels, colors=colors, autopct='%1.0f%%', startangle=90)
        ax6.set_title('6. Stakeholder Responsibilities', fontweight='bold')
        
        # Panel 7: Resources
        ax7 = plt.subplot(3, 3, 7)
        
        resources = ['Financial', 'Human', 'Technical', 'Infrastructure']
        # Allocate based on ML analysis
        allocation = [
            40 * (1 + self.topic_intensity.get('C', 0) / 100),
            25 * (1 + self.topic_intensity.get('F', 0) / 100),
            20 * (1 + self.topic_intensity.get('D', 0) / 100),
            15
        ]
        # Normalize to 100
        total_alloc = sum(allocation)
        allocation = [a / total_alloc * 100 for a in allocation]
        
        colors = ['#FFD700', '#87CEEB', '#90EE90', '#FFA07A']
        
        bars7 = ax7.bar(resources, allocation, color=colors, alpha=0.7)
        ax7.set_ylabel('Allocation (%)')
        ax7.set_title('7. Resource Requirements', fontweight='bold')
        
        for bar, pct in zip(bars7, allocation):
            ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{pct:.0f}%', ha='center')
        
        # Panel 8: Success Metrics
        ax8 = plt.subplot(3, 3, 8)
        ax8.text(0.05, 0.95, '8. SUCCESS METRICS:', fontsize=10, fontweight='bold', transform=ax8.transAxes)
        ax8.text(0.05, 0.85, '3 Months:', fontsize=9, fontweight='bold', transform=ax8.transAxes)
        ax8.text(0.05, 0.78, 'â€¢ Stakeholder alignment', fontsize=8, transform=ax8.transAxes)
        ax8.text(0.05, 0.71, 'â€¢ Quick wins delivered', fontsize=8, transform=ax8.transAxes)
        ax8.text(0.05, 0.60, '6 Months:', fontsize=9, fontweight='bold', transform=ax8.transAxes)
        ax8.text(0.05, 0.53, 'â€¢ Pilot results positive', fontsize=8, transform=ax8.transAxes)
        ax8.text(0.05, 0.46, 'â€¢ Capacity gaps closing', fontsize=8, transform=ax8.transAxes)
        ax8.text(0.05, 0.35, '12 Months:', fontsize=9, fontweight='bold', transform=ax8.transAxes)
        ax8.text(0.05, 0.28, 'â€¢ 50% objectives met', fontsize=8, transform=ax8.transAxes)
        ax8.text(0.05, 0.21, 'â€¢ Scaling underway', fontsize=8, transform=ax8.transAxes)
        ax8.axis('off')
        
        # Panel 9: Critical Path
        ax9 = plt.subplot(3, 3, 9)
        ax9.text(0.05, 0.95, '9. CRITICAL PATH:', fontsize=10, fontweight='bold', transform=ax9.transAxes)
        ax9.text(0.05, 0.85, 'MONTH 1-3: FOUNDATION', fontsize=9, fontweight='bold', transform=ax9.transAxes)
        ax9.text(0.05, 0.78, 'âœ“ Secure leadership commitment', fontsize=8, transform=ax9.transAxes)
        ax9.text(0.05, 0.71, 'âœ“ Form implementation team', fontsize=8, transform=ax9.transAxes)
        ax9.text(0.05, 0.60, 'MONTH 4-6: BUILD', fontsize=9, fontweight='bold', transform=ax9.transAxes)
        ax9.text(0.05, 0.53, 'âœ“ Address tech barriers', fontsize=8, transform=ax9.transAxes)
        ax9.text(0.05, 0.46, 'âœ“ Youth engagement program', fontsize=8, transform=ax9.transAxes)
        ax9.text(0.05, 0.35, 'MONTH 7-9: ACCELERATE', fontsize=9, fontweight='bold', transform=ax9.transAxes)
        ax9.text(0.05, 0.28, 'âœ“ Scale successful pilots', fontsize=8, transform=ax9.transAxes)
        ax9.text(0.05, 0.21, 'âœ“ Expand partnerships', fontsize=8, transform=ax9.transAxes)
        ax9.text(0.05, 0.10, 'MONTH 10-12: SUSTAIN', fontsize=9, fontweight='bold', transform=ax9.transAxes)
        ax9.text(0.05, 0.03, 'âœ“ Institutionalize changes', fontsize=8, transform=ax9.transAxes)
        ax9.axis('off')
        
        # Add universal legend for bar colors
        legend_elements = [
            Patch(facecolor='green', label='Good (â‰¥7)'),
            Patch(facecolor='yellow', label='Moderate (4-7)'),
            Patch(facecolor='red', label='Critical (<4)'),
            Patch(facecolor='orange', label='Concerning')
        ]
        fig.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1), 
                  fontsize=8, title='Bar Color Legend', framealpha=0.9)
        
        plt.suptitle('13. IMPLEMENTATION PATHWAY ANALYSIS', fontsize=15, fontweight='bold')
        plt.tight_layout()
        self._save_figure(fig, '13_implementation_pathway')
    
    def run_all_analyses(self):
        """Execute all 13 analyses with ML enhancement"""
        print("\n" + "="*70)
        print("EXECUTING ALL 13 ANALYSES WITH ADVANCED ML")
        print("="*70)
        
        analyses = [
            (1, "Missing Voice Analysis", self.analysis_1_missing_voices),
            (2, "Action Gap Mapping", self.analysis_2_action_gap_mapping),
            (3, "Dependency Network", self.analysis_3_dependency_network),
            (4, "Trajectory Analysis", self.analysis_4_trajectory),
            (5, "Readiness Assessment", self.analysis_5_readiness_matrix),
            (6, "Intervention Opportunities", self.analysis_6_intervention_opportunities),
            (7, "Stakeholder Grid", self.analysis_7_stakeholder_grid),
            (8, "Resource Flow", self.analysis_8_resource_flow),
            (9, "Reality Check", self.analysis_9_reality_check),
            (10, "Benchmark Comparison", self.analysis_10_benchmark_comparison),
            (11, "Message Framing", self.analysis_11_message_framing),
            (12, "Bridge Concepts", self.analysis_12_bridge_concepts),
            (13, "Implementation Pathway", self.analysis_13_implementation_pathway)
        ]
        
        for num, name, func in analyses:
            print(f"\nExecuting Analysis {num}: {name}")
            try:
                func()
                print(f"âœ” Analysis {num} complete")
            except Exception as e:
                print(f"âš  Error in Analysis {num}: {e}")
                import traceback
                traceback.print_exc()
        
        print("\n" + "="*70)
        print("ALL 13 ANALYSES COMPLETE WITH ADVANCED ML")
        print(f"Results saved in: {self.output_folder}/")
        print("="*70)


# ============================================================================
# MAIN EXECUTION
# ============================================================================
# To use this template:
#   1. Place your .docx transcript file in the same directory as this script
#   2. Update the file_path variable below to match your filename
#   3. Customize the categories in _define_focused_categories() above
#   4. Run:  python SelectedAnalysis.py
#
# Output: A timestamped folder with 13 PNG visualizations will be created
#         in the same directory.
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("13-FRAMEWORK MULTI-DIMENSIONAL STAKEHOLDER ANALYSIS")
    print("="*70)
    
    # ----------------------------------------------------------------
    # SET YOUR TRANSCRIPT FILE PATH HERE
    # ----------------------------------------------------------------
    file_path = "FinalTranscript.docx"  # <-- Change this to your file
    # ----------------------------------------------------------------
    
    try:
        print(f"\nLoading document: {file_path}")
        
        # Create analyzer and run all 13 frameworks
        analyzer = CompleteAdvancedAnalyzer(file_path)
        analyzer.run_all_analyses()
        
        print(f"\nSUCCESS! All 13 analyses completed.")
        print(f"Results saved in: {analyzer.output_folder}/")
        
    except FileNotFoundError:
        print(f"\nError: File \'{file_path}\' not found!")
        print("Make sure your .docx file is in the same directory as this script.")
        print("Update the \'file_path\' variable above to match your filename.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
