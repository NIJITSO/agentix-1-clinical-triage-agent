import React, { useCallback, useEffect, useState } from 'react';
import { Boxes, RefreshCw } from 'lucide-react';
import { apiClient } from '../api/client';
import { ErrorBanner, LoadingState } from '../components/ui/FeedbackStates';
import type { ModelRuntime, ModelStackReport } from '../types';

const STATE_COLOR: Record<string, string> = {
  ready: 'var(--status-success)',
  loading: 'var(--status-warning)',
  idle: 'var(--text-muted)',
  unavailable: 'var(--status-critical)',
  disabled: 'var(--text-muted)',
};

export const ModelStack: React.FC = () => {
  const [data, setData] = useState<ModelStackReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await apiClient.getModelStack());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cannot reach the model stack endpoint.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const stateBadge = (model: ModelRuntime) => (
    <span
      className="mono"
      style={{ fontSize: 11, color: STATE_COLOR[model.state] ?? 'var(--text-secondary)' }}
    >
      {model.state.toUpperCase()}
    </span>
  );

  return (
    <div className="stack-md">
      <div className="page-header">
        <div>
          <h1 className="page-title">Model Stack & MCP Link</h1>
          <p className="page-desc">
            Every tool runs a pretrained model or a deterministic clinical engine. The API calls
            all of them through one MCP model server.
          </p>
        </div>
        <button type="button" className="btn" onClick={() => void load()} disabled={loading}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {error && <ErrorBanner title="Model Stack Unavailable" message={error} />}

      {!data && loading && <LoadingState label="Reading the MCP model server..." />}

      {data && (
        <>
          <div className="grid-4">
            <div className="panel-blueprint" style={{ padding: '14px 16px' }}>
              <div className="section-heading" style={{ marginBottom: 6 }}>MCP Server</div>
              <div
                className="mono"
                style={{
                  fontSize: 18,
                  fontWeight: 600,
                  color: data.mcp.connected ? 'var(--status-success)' : 'var(--status-critical)',
                }}
              >
                {data.mcp.connected ? 'CONNECTED' : 'OFFLINE'}
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                {data.mcp.transport} · {data.mcp.tool_count} tools
              </div>
            </div>

            <div className="panel-blueprint" style={{ padding: '14px 16px' }}>
              <div className="section-heading" style={{ marginBottom: 6 }}>Tool Transport</div>
              <div className="mono" style={{ fontSize: 18, fontWeight: 600, color: 'var(--accent-primary)' }}>
                {data.transport_mode.toUpperCase()}
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                status from {data.status_source}
              </div>
            </div>

            <div className="panel-blueprint" style={{ padding: '14px 16px' }}>
              <div className="section-heading" style={{ marginBottom: 6 }}>Reasoning Brain</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600, color: 'var(--text-primary)' }}>
                {data.llm.active_mode}
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                {data.llm.hf_model}
              </div>
            </div>

            <div className="panel-blueprint" style={{ padding: '14px 16px' }}>
              <div className="section-heading" style={{ marginBottom: 6 }}>Device Policy</div>
              <div className="mono" style={{ fontSize: 18, fontWeight: 600, color: 'var(--text-primary)' }}>
                {data.device.toUpperCase()}
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                {data.mcp.calls} calls · {data.mcp.failures} failures
              </div>
            </div>
          </div>

          {data.fallbacks.length > 0 && (
            <div className="alert-banner" role="alert">
              <div style={{ fontWeight: 600, fontSize: 13, color: '#fca5a5' }}>
                Recent in-process fallbacks
              </div>
              {data.fallbacks.map((item, idx) => (
                <div key={idx} className="mono" style={{ fontSize: 12 }}>
                  {item}
                </div>
              ))}
            </div>
          )}

          <section className="panel" aria-labelledby="model-table-heading">
            <div className="panel-header">
              <h2 id="model-table-heading" className="panel-title">
                <Boxes size={15} color="var(--accent-primary)" /> Tool → Pretrained Model
              </h2>
              <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                {data.models.length} ENGINES
              </span>
            </div>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Tool</th>
                    <th>Model / Engine</th>
                    <th>Backend</th>
                    <th>State</th>
                    <th>Device</th>
                    <th>Load</th>
                  </tr>
                </thead>
                <tbody>
                  {data.models.map((model) => (
                    <tr key={model.key}>
                      <td className="mono" style={{ color: 'var(--accent-primary)', fontWeight: 600 }}>
                        {model.tool_ids.join(', ')}
                      </td>
                      <td>
                        <div className="mono" style={{ fontSize: 12 }}>{model.model_id}</div>
                        <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                          {model.purpose}
                        </div>
                        {model.last_error && (
                          <div className="mono" style={{ fontSize: 11, color: 'var(--status-critical)' }}>
                            {model.last_error}
                          </div>
                        )}
                      </td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{model.backend}</td>
                      <td>{stateBadge(model)}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{model.device}</td>
                      <td className="mono tabular" style={{ fontSize: 11.5 }}>
                        {model.load_ms !== null ? `${model.load_ms} ms` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">MCP Tools Exposed</h2>
            </div>
            <div className="panel-body">
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {data.mcp.tools.map((tool) => (
                  <span
                    key={tool}
                    className="mono"
                    style={{
                      fontSize: 11,
                      padding: '2px 8px',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: 4,
                      color: 'var(--text-secondary)',
                    }}
                  >
                    {tool}
                  </span>
                ))}
              </div>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
