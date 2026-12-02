const VERTEX_PROVIDER_IDS = new Set(["google-vertex", "anthropic-vertex"]);

export function rejectVertexProvider(providerId: string): void {
  if (!VERTEX_PROVIDER_IDS.has(providerId)) {
    return;
  }
  throw new Error(`Vertex AI routing is unsupported for provider ${JSON.stringify(providerId)}`);
}

export function hasVertexProvider(providers: Record<string, unknown>): boolean {
  return [...VERTEX_PROVIDER_IDS].some((providerId) =>
    Object.hasOwn(providers, providerId),
  );
}

export function filterVertexProviders<T>(providers: Record<string, T>): Record<string, T> {
  let filtered: Record<string, T> | undefined;
  for (const providerId of VERTEX_PROVIDER_IDS) {
    if (!Object.hasOwn(providers, providerId)) {
      continue;
    }
    filtered ??= { ...providers };
    delete filtered[providerId];
  }
  return filtered ?? providers;
}
