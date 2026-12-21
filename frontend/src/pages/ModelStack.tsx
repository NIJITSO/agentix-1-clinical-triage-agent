import React, { useCallback, useEffect, useState } from 'react';
import { Boxes, RefreshCw } from 'lucide-react';
import { apiClient, getClinicianToken, setClinicianToken } from '../api/client';
import type { KnowledgeDocumentSummary } from '../api/client';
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
  const [documents, setDocuments] = useState<KnowledgeDocumentSummary[]>([]);
  const [token, setToken] = useState(() => getClinicianToken());
  const [docTitle, setDocTitle] = useState('');
  const [docCategory, setDocCategory] = useState('approved_triage_protocols');
  const [docFile, setDocFile] = useState<File | null>(null);
  const [kbBusy, setKbBusy] = useState(false);
  const [kbMessage, setKbMessage] = useState<string | null>(null);
  const [kbError, setKbError] = useState<string | null>(null);

  const loadDocuments = useCallback(async () => {
    try {
      setDocuments((await apiClient.listKnowledgeDocuments()).documents);
    } catch (err) {
      if (getClinicianToken()) {
        setKbError(err instanceof Error ? err.message : 'Cannot list knowledge-base documents.');
      }
    }
  }, []);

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
    void loadDocuments();
  }, [loadDocuments]);

  useEffect(() => {
    void load();
  }, [load]);

  const handleUpload = async (event: React.FormEvent) => {
    event.preventDefault();
    setKbError(null);
    setKbMessage(null);
    if (!token.trim()) {
      setKbError('A clinician access token is required to ingest a document.');
      return;
    }
    if (!docTitle.trim() || !docFile) {
      setKbError('A title and a file (PDF, DOCX or TXT) are required.');
      return;
    }
    setClinicianToken(token.trim());
    setKbBusy(true);
    try {
      const res = await apiClient.uploadKnowledgeDocument({
        title: docTitle.trim(),
        category: docCategory.trim() || 'approved_triage_protocols',
        file: docFile,
      });
      setKbMessage(
        `${res.document.document_id}: ${res.chunks} chunk(s) indexed as ${res.document.approval_status}. ${res.message}`,
      );
      setDocTitle('');
      setDocFile(null);
      void loadDocuments();
    } catch (err) {
      setKbError(err instanceof Error ? err.message : 'Document ingestion failed.');
    } finally {
      setKbBusy(false);
    }
  };

  const handleApprove = async (documentId: string) => {
    setKbError(null);
    setKbMessage(null);
    if (!token.trim()) {
      setKbError('A clinician access token is required to approve a document.');
      return;
    }
    setClinicianToken(token.trim());
    setKbBusy(true);
    try {
      const res = await apiClient.approveKnowledgeDocument(documentId);
      setKbMessage(`${res.document.document_id} is now ${res.document.approval_status}.`);
      void loadDocuments();
    } catch (err) {
      setKbError(err instanceof Error ? err.message : 'Approval failed.');
    } finally {
      setKbBusy(false);
    }
  };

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
              <div className="section-heading" style={{ marginBottom: 6 }}>Reasoning Model</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600, color: 'var(--text-primary)' }}>
                {data.llm.active_mode}
              </div>
              {data.llm.active_mode !== 'deterministic' && (
                <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  {data.llm.active_mode === 'hf' ? data.llm.hf_model : data.llm.ollama_model}
                </div>
              )}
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

          <section className="panel" aria-labelledby="kb-heading">
            <div className="panel-header">
              <h2 id="kb-heading" className="panel-title">
                Knowledge Base Documents (RAG)
              </h2>
              <span className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                {documents.length} DOCUMENTS
              </span>
            </div>
            <div className="panel-body stack-md">
              <form onSubmit={(e) => void handleUpload(e)} className="stack-md">
                <div className="grid-3">
                  <div>
                    <label className="field-label" htmlFor="kb-title">Title</label>
                    <input
                      id="kb-title"
                      className="input"
                      placeholder="e.g. Sepsis Screening Protocol 2026"
                      value={docTitle}
                      onChange={(e) => setDocTitle(e.target.value)}
                    />
                  </div>
                  <div>
                    <label className="field-label" htmlFor="kb-category">Category</label>
                    <input
                      id="kb-category"
                      className="input"
                      value={docCategory}
                      onChange={(e) => setDocCategory(e.target.value)}
                    />
                  </div>
                  <div>
                    <label className="field-label" htmlFor="kb-file">Document (PDF, DOCX, TXT)</label>
                    <input
                      id="kb-file"
                      type="file"
                      accept=".pdf,.docx,.txt,.md"
                      className="input"
                      onChange={(e) => setDocFile(e.target.files?.[0] ?? null)}
                    />
                  </div>
                </div>
                <div className="grid-3">
                  <div>
                    <label className="field-label" htmlFor="kb-token">Clinician Access Token *</label>
                    <input
                      id="kb-token"
                      type="password"
                      autoComplete="off"
                      className="input mono"
                      placeholder="Issued by the server (AGENTIX_CLINICIAN_TOKENS)"
                      value={token}
                      onChange={(e) => setToken(e.target.value)}
                    />
                  </div>
                  <div style={{ display: 'flex', alignItems: 'flex-end' }}>
                    <button type="submit" className="btn btn-primary btn-sm" disabled={kbBusy}>
                      {kbBusy ? 'Working...' : 'Ingest Document'}
                    </button>
                  </div>
                </div>
                <div className="field-hint">
                  New documents are indexed as pending_review. They need clinician approval before
                  they count as approved protocol evidence.
                </div>
              </form>

              {kbError && <ErrorBanner title="Knowledge Base Error" message={kbError} />}
              {kbMessage && (
                <div className="mono" style={{ fontSize: 12, color: 'var(--status-success)' }}>
                  {kbMessage}
                </div>
              )}

              {documents.length > 0 && (
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Document ID</th>
                        <th>Title</th>
                        <th>Status</th>
                        <th>Chunks</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {documents.map((doc) => (
                        <tr key={doc.document_id}>
                          <td className="mono" style={{ fontSize: 11.5 }}>{doc.document_id}</td>
                          <td>{doc.title}</td>
                          <td className="mono" style={{ fontSize: 11.5 }}>{doc.approval_status}</td>
                          <td className="mono tabular">{doc.chunk_count}</td>
                          <td>
                            {doc.approval_status === 'pending_review' ? (
                              <button
                                type="button"
                                className="btn btn-sm"
                                disabled={kbBusy}
                                onClick={() => void handleApprove(doc.document_id)}
                              >
                                Approve
                              </button>
                            ) : (
                              <span style={{ color: 'var(--text-muted)' }}>—</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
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
