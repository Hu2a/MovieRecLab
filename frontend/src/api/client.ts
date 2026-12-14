export class ApiError extends Error {
  constructor(message: string, public status: number, public code: string, public requestId?: string) { super(message); }
}
type PosterOverride = { url: string; source_url: string };
let posterOverrides: Promise<Record<string, PosterOverride>> | undefined;
async function withLocalPosters<T>(data: T): Promise<T> {
  posterOverrides ??= fetch('/local-posters/index.json', { cache: 'no-cache' })
    .then(response => response.ok ? response.json() : {}).catch(() => ({}));
  const overrides = await posterOverrides;
  function visit(value: unknown): void {
    if (!value || typeof value !== 'object') return;
    if (Array.isArray(value)) { value.forEach(visit); return; }
    const item = value as Record<string, unknown>;
    const override = overrides[`${item.dataset_id}:${item.raw_id}`];
    if (typeof item.movie_id === 'number' && override && /^\/local-posters\/ml-(1m|latest-small)\/[1-9][0-9]*\.jpg$/.test(override.url)) {
      item.poster_url = override.url;
      item.poster_source_url = override.source_url;
    }
    Object.values(item).forEach(visit);
  }
  visit(data);
  return data;
}
export async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, { ...options, credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', ...options.headers } });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    throw new ApiError('连接失败，请确认本地服务已启动后重试。', 0, 'network_error');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(data?.message ?? `服务返回 ${response.status}`, response.status,
    data?.code ?? 'server_error', data?.request_id);
  return withLocalPosters(data as T);
}
export type Movie = { movie_id: number; dataset_id: string; raw_id: number; title: string;
  display_title?: string; directors?: string[]; cast?: string[]; source_url?: string; explanation?: string; year: number | null; genres: string[]; overview: string | null; poster_url: string | null };
export type Catalog = { items: Movie[]; total: number; page: number; page_size: number };
export type Account = { id: number; username_norm: string; role: string; ml_user_id: number | null;
  version: number; dataset_id: string; as_of: number };
export type Contribution = { seed_movie_id: number; seed_title: string | null;
  similarity: number; weight: number; contribution: number };
export type RecommendationItem = Movie & { sources: string[]; raw_score: number;
  rerank?: { rank: number; original_rank: number; relevance: number; redundancy: number;
    mmr_score: number; genre_missing: boolean } | null;
  source_rank: number; score_type: string; ranking_scores?: Record<string, number>; rrf_score?: number; evidence: Contribution[];
  source_scores?: Record<string, number>; source_ranks?: Record<string, number>; fallback?: boolean };
export type Recommendations = { items: RecommendationItem[]; model_version: string;
  profile_version: number; as_of: number;
  mmr_lambda?: number | null;
  request_id: string; strategy: string; fallback: string; shortfall_reason: string | null;
  stages: { stage: string; source: string; requested: number; returned: number; input_count?: number | null; elapsed_ms?: number | null;
    lambda_value?: number | null; genre_missing_count?: number | null;
    candidates?: { movie_raw_id: number; score: number; rank: number; sources?: string[];
      original_rank?: number; relevance?: number; redundancy?: number; genre_missing?: boolean }[] | null }[];
  source_report?: { route_counts: Record<string, number>; pair_intersections: Record<string, number>;
    unique_counts: Record<string, number>; union_count: number; fused_count: number; fallback_count: number } | null };
