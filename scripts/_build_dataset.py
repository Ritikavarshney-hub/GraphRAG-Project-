"""Builds data/benchmarks/graphmind_bench_v1.json (kept as code so the gold data is reviewable)."""
import json
from pathlib import Path

A, B, R, D, G = "attention_is_all_you_need.pdf", "bert.pdf", "roberta.pdf", "dpr.pdf", "rag.pdf"


def q(id, cat, question, answer, kws, pages, snippets=()):
    return {"id": id, "category": cat, "question": question, "expected_answer": answer, "answer_keywords": kws,
            "relevant_docs": sorted({d for d, _ in pages}), "relevant_pages": [{"doc_name": d, "page": p} for d, p in pages],
            "source_snippets": list(snippets), "annotation": "author-annotated from PDF text (Claude); not human-verified"}


Q = [
 # ---------------- single hop ----------------
 q("S01","single_hop","How many attention heads does the Transformer use in its multi-head attention?","The Transformer employs h = 8 parallel attention heads, each with dk = dv = 64.",["8|eight"],[(A,5)],["In this work we employ h = 8 parallel attention layers, or heads."]),
 q("S02","single_hop","What BLEU score does the Transformer achieve on the WMT 2014 English-to-German translation task?","28.4 BLEU (big model), over 2 BLEU better than previous best results including ensembles.",["28.4"],[(A,1),(A,8)],["Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task"]),
 q("S03","single_hop","What BLEU score does the Transformer reach on WMT 2014 English-to-French?","41.8 BLEU, a new single-model state of the art, after training for 3.5 days on eight GPUs.",["41.8"],[(A,1)],["new single-model state-of-the-art BLEU score of 41.8"]),
 q("S04","single_hop","Which optimizer and beta values were used to train the Transformer?","Adam with beta1 = 0.9, beta2 = 0.98 and epsilon = 1e-9.",["Adam","0.98"],[(A,7)],["We used the Adam optimizer [20] with β1 = 0.9, β2 = 0.98 and ϵ = 10−9."]),
 q("S05","single_hop","How many identical layers make up the Transformer encoder stack?","N = 6 identical layers.",["6|six"],[(A,3)],["The encoder is composed of a stack of N = 6 identical layers."]),
 q("S06","single_hop","What percentage of input tokens does BERT select for masking during pre-training?","15% of the WordPiece tokens in each sequence are selected at random.",["15%|15 %|15 percent"],[(B,4),(R,2)],["we mask 15% of all WordPiece tokens in each sequence at random."]),
 q("S07","single_hop","How many parameters does BERT-large have?","About 340M parameters (L=24, H=1024, A=16).",["340M|340 million"],[(B,3)],["BERTLARGE (L=24, H=1024, A=16, Total Parameters=340M)"]),
 q("S08","single_hop","Which corpora were used to pre-train BERT?","BooksCorpus (800M words) and English Wikipedia (2,500M words).",["BooksCorpus","Wikipedia"],[(B,5)],["we use the BooksCorpus (800M words) (Zhu et al., 2015) and English Wikipedia (2,500M words)."]),
 q("S09","single_hop","What GLUE score does BERT achieve?","BERT pushes the GLUE score to 80.5% (7.7 point absolute improvement).",["80.5"],[(B,1)],["pushing the GLUE score to 80.5%"]),
 q("S10","single_hop","How much uncompressed text does RoBERTa consider for pre-training in total?","Over 160GB of uncompressed text across five English corpora.",["160GB|160 GB"],[(R,3)],["totaling over 160GB of uncompressed text"]),
 q("S11","single_hop","What does the name RoBERTa stand for?","Robustly optimized BERT approach.",["robustly optimized"],[(R,1),(R,6)],["We call this configuration RoBERTa for Robustly optimized BERT approach."]),
 q("S12","single_hop","Which library does DPR use to index the dense passage vectors?","FAISS, an efficient open-source library for similarity search over dense vectors.",["FAISS"],[(D,3)],["index them using FAISS (Johnson et al., 2017) offline"]),
 q("S13","single_hop","Which model is used as the generator in RAG?","BART-large, a pre-trained seq2seq transformer with 400M parameters.",["BART"],[(G,2),(G,3)],["We use BART-large [32], a pre-trained seq2seq transformer [58] with 400M parameters."]),
 q("S14","single_hop","How many passages does the DPR retrieval corpus contain?","About 21 million passages.",["21 million|21M|21-million"],[(D,2)],["21 million passages in our experiments"]),
 # ---------------- multi hop ----------------
 q("M01","multi_hop","RAG's retriever is initialized from a pre-trained model. Which model is that, and what networks does that model use as its encoders?","RAG initialises its retriever with the pre-trained DPR bi-encoder; DPR uses two independent BERT-base (uncased) networks as question and passage encoders.",["DPR","BERT"],[(G,3),(D,3)],["We use a pre-trained bi-encoder from DPR to initialize our retriever","we use two independent BERT (Devlin et al., 2019) networks (base, uncased)"]),
 q("M02","multi_hop","RoBERTa drops one of BERT's two pre-training objectives. Which objective is removed and which one is kept?","RoBERTa removes the next sentence prediction (NSP) objective and keeps masked language modeling (MLM).",["next sentence prediction|NSP","masked language|MLM"],[(R,1),(R,2),(B,2)],["(2) removing the next sentence prediction objective"]),
 q("M03","multi_hop","BERT's architecture is based on the model of which earlier paper, and how many attention heads does that paper's base model use?","BERT is a multi-layer bidirectional Transformer encoder based on Vaswani et al. (2017), 'Attention Is All You Need', whose model uses 8 attention heads.",["Transformer","8|eight"],[(B,3),(A,5)],["a multi-layer bidirectional Transformer encoder based on the original implementation described in Vaswani et al. (2017)"]),
 q("M04","multi_hop","What top-20 retrieval accuracy on Natural Questions does the retriever used inside RAG achieve, compared with BM25?","RAG uses DPR, which reaches 78.4% top-20 accuracy on Natural Questions versus 59.1% for BM25.",["78.4","59.1"],[(G,2),(G,3),(D,5)],["e.g., 78.4% vs. 59.1% for top-20 accuracy on Natural Questions"]),
 q("M05","multi_hop","RoBERTa begins by re-implementing which model, and how many parameters does that model's base configuration have?","RoBERTa re-implements BERT; BERT-base has about 110M parameters (L=12, H=768, A=12).",["BERT","110M|110 million"],[(R,4),(B,3)],["same configuration as BERTBASE (L = 12, H = 768, A = 12, 110M params)"]),
 q("M06","multi_hop","RAG's generator is a seq2seq transformer. What BLEU score did the original Transformer paper report on WMT 2014 English-to-German?","The original Transformer ('Attention Is All You Need') reported 28.4 BLEU on WMT 2014 English-to-German.",["28.4"],[(G,3),(A,1),(A,8)],[]),
 q("M07","multi_hop","DPR builds its encoders from BERT. On how much text was BERT pre-trained?","BERT was pre-trained on BooksCorpus (800M words) and English Wikipedia (2,500M words).",["800M","2,500M|2500M|2.5B"],[(D,3),(B,5)],[]),
 # ---------------- relationship ----------------
 q("R01","relationship","On which datasets or tasks is RAG evaluated?","Open-domain QA (Natural Questions, TriviaQA, WebQuestions, CuratedTrec), MS-MARCO and Jeopardy question generation, and FEVER fact verification.",["Natural Questions","WebQuestions","CuratedTrec","MS-MARCO","Jeopardy","FEVER"],[(G,2),(G,4)],[]),
 q("R02","relationship","Which model does RoBERTa improve upon, and what changes does it make?","It improves BERT by training longer with bigger batches over more data, removing next sentence prediction, training on longer sequences and dynamically changing the masking pattern.",["BERT","dynamic|dynamically","next sentence prediction|NSP","bigger batches|larger batches|more data"],[(R,1)],[]),
 q("R03","relationship","What two kinds of memory does RAG combine, and what implements each?","Parametric memory: a pre-trained seq2seq model (BART); non-parametric memory: a dense vector index of Wikipedia accessed with a pre-trained neural retriever (DPR).",["parametric","non-parametric","Wikipedia"],[(G,1),(G,2)],[]),
 q("R04","relationship","Which sparse retrieval baseline does DPR compare against?","BM25 (a Lucene-BM25 system); DPR outperforms it by 9%-19% absolute top-20 accuracy.",["BM25"],[(D,1),(D,5)],[]),
 q("R05","relationship","Which pre-training tasks does BERT use?","A masked language model (MLM) task and a next sentence prediction (NSP) task.",["masked language|MLM","next sentence prediction|NSP"],[(B,2),(B,4)],[]),
 q("R06","relationship","What training trick does DPR use to obtain negative passages efficiently?","In-batch negatives: other questions' positive passages in the same mini-batch serve as negatives.",["in-batch"],[(D,3),(D,4)],[]),
 # ---------------- comparison ----------------
 q("C01","comparison","Compare the sizes of BERT-base and BERT-large.","BERT-base: 12 layers, hidden 768, 12 heads, 110M parameters; BERT-large: 24 layers, hidden 1024, 16 heads, 340M parameters.",["110M","340M"],[(B,3)],[]),
 q("C02","comparison","What is the difference between RAG-Sequence and RAG-Token?","RAG-Sequence uses the same retrieved document to generate the whole output sequence; RAG-Token can use a different document for each target token.",["same document|same retrieved document","different document|each target token|per token|per-token"],[(G,3)],[]),
 q("C03","comparison","How does dynamic masking compare with static masking in RoBERTa's experiments?","Static masking reuses masks (data duplicated 10 times); dynamic masking generates a new mask every time a sequence is fed; dynamic masking is comparable or slightly better and is more efficient.",["dynamic","static","comparable|slightly better"],[(R,4)],[]),
 q("C04","comparison","How does DPR's top-5 retrieval accuracy compare with BM25?","DPR reaches 65.2% top-5 accuracy versus 42.9% for BM25.",["65.2","42.9"],[(D,2)],[]),
 q("C05","comparison","Compare the Transformer's BLEU scores on English-to-German and English-to-French WMT 2014.","28.4 BLEU on English-to-German and 41.8 BLEU on English-to-French.",["28.4","41.8"],[(A,1)],[]),
 # ---------------- unanswerable ----------------
 q("U01","unanswerable","What accuracy does GPT-4 achieve on the MMLU benchmark according to these papers?","Not answerable from the corpus.",[],[]),
 q("U02","unanswerable","How many parameters does the RAG retriever have when trained on Chinese Wikipedia?","Not answerable from the corpus.",[],[]),
 q("U03","unanswerable","Which paper in the collection proposes the LLaMA model?","Not answerable from the corpus.",[],[]),
 q("U04","unanswerable","What is the carbon footprint, in tons of CO2, of training RoBERTa?","Not answerable from the corpus.",[],[]),
 q("U05","unanswerable","What learning rate does the Transformer paper use for image classification on ImageNet?","Not answerable from the corpus.",[],[]),
]

ds = {"name": "graphmind_bench_v1",
      "description": "37 questions over 5 arXiv papers (Transformer, BERT, RoBERTa, DPR, RAG). Gold answers and pages were "
                     "annotated by Claude from the extracted PDF text and spot-checked by text search; NOT human-verified. "
                     "Page numbers are 1-based physical PDF pages of the exact arXiv versions in scripts/download_sample_papers.py.",
      "corpus": [A, B, R, D, G], "questions": Q}
out = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "graphmind_bench_v1.json"
out.write_text(json.dumps(ds, indent=2, ensure_ascii=False), encoding="utf-8")
print(len(Q), "questions ->", out)
