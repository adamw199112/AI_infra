// Index and query must handle "KV cache", "kv_cache" and "kv-cache" alike.
export const normalize = text => text.toLowerCase().replace(/[\s_-]+/g, '')
