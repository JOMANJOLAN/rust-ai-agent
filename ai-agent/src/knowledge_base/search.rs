use crate::{
    knowledge_base::embed::{embed_text, embed_texts},
    llm_router::constant::EMBEDDING_3,
};
use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
};

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub text: String,
    pub similarity: f32,
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let a_norm = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    if a_norm == 0.0 {
        return 0.0;
    }
    let b_norm = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if b_norm == 0.0 {
        return 0.0;
    }
    let dot = a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    dot / (a_norm * b_norm)
}

struct ScoredIndex {
    similarity: f32,
    index: usize,
}

impl PartialEq for ScoredIndex {
    fn eq(&self, other: &Self) -> bool {
        self.similarity == other.similarity
    }
}

impl Eq for ScoredIndex {}

impl Ord for ScoredIndex {
    fn cmp(&self, other: &Self) -> Ordering {
        self.similarity.total_cmp(&other.similarity)
    }
}

impl PartialOrd for ScoredIndex {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub async fn vector_search(
    query: &str,
    chunks: &[String],
    top_k: usize,
) -> anyhow::Result<Vec<SearchHit>> {
    if chunks.is_empty() || top_k == 0 {
        return Ok(Vec::new());
    }

    let query_embedding = embed_text(query, EMBEDDING_3).await?;
    let chunk_embeddings = embed_texts(chunks, EMBEDDING_3).await?;

    let mut heap = BinaryHeap::with_capacity(top_k + 1);
    for (index, chunk_embeding) in chunk_embeddings.iter().enumerate() {
        let similarity = cosine_similarity(&query_embedding, chunk_embeding);
        heap.push(Reverse(ScoredIndex { similarity, index }));
        if heap.len() > top_k {
            heap.pop();
        }
    }

    let mut ranked = heap.into_vec();
    ranked.sort();

    let hits = ranked
        .iter()
        .map(|&Reverse(ScoredIndex { similarity, index })| SearchHit {
            similarity,
            text: chunks[index].clone(),
        })
        .collect();

    Ok(hits)
}
