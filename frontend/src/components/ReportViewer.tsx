import React, { useState } from 'react';
import { CheckCircle2, FileText, MessageSquarePlus, Pencil, XCircle } from 'lucide-react';
import type { ClinicalTriageReport, HumanValidationPayload } from '../types';

interface ReportViewerProps {
  report: ClinicalTriageReport;
  onValidate?: (payload: HumanValidationPayload) => Promise<void>;
  validating?: boolean;
}

export const ReportViewer: React.FC<ReportViewerProps> = ({
  report,
  onValidate,
  validating = false,
}) => {
  const [reviewerId, setReviewerId] = useState('DR-NAFI-01');
  const [reviewerRole, setReviewerRole] = useState('emergency_physician');
  const [modifiedPriority, setModifiedPriority] = useState('');
  const [notes, setNotes] = useState('');

  const submitDecision = async (action: HumanValidationPayload['action']) => {
    if (!onValidate) return;
    await onValidate({
      action,
      reviewer_id: reviewerId.trim() || 'clinician-1',
      reviewer_role: reviewerRole,
      modified_priority: action === 'Modify' ? modifiedPriority || 'ESI-1 Immediate' : undefined,
      additional_notes: notes || undefined,
    });
  };

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
        <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
          <FileText size={18} /> Explainable Triage Report ({report.report_id})
        </h3>
        <span
          className={`badge ${
            report.validation_status === 'approved'
              ? 'badge-ok'
              : report.validation_status === 'rejected'
              ? 'badge-critical'
              : 'badge-warn'
          }`}
        >
          Validation: {report.validation_status}
        </span>
      </div>

      <p className="muted" style={{ marginTop: '0.35rem' }}>
        {report.prototype_notice}
      </p>

      <div style={{ background: '#f8fafc', padding: '0.85rem', borderRadius: '8px', border: '1px solid #dde4ee', marginBottom: '0.85rem' }}>
        <strong>Clinical Summary:</strong>
        <p style={{ margin: '0.35rem 0 0' }}>{report.patient_summary}</p>
      </div>

      <div className="grid-2" style={{ marginBottom: '0.85rem' }}>
        <div>
          <strong>Extracted Symptoms</strong>
          <div className="pill-list">
            {report.symptoms.length > 0 ? (
              report.symptoms.map((s, i) => (
                <span key={i} className="pill">
                  {s}
                </span>
              ))
            ) : (
              <span className="muted">None</span>
            )}
          </div>
        </div>
        <div>
          <strong>Abnormal Observations</strong>
          <div className="pill-list">
            {report.clinical_observations.length > 0 ? (
              report.clinical_observations.map((o, i) => (
                <span key={i} className="pill">
                  {o}
                </span>
              ))
            ) : (
              <span className="muted">None detected</span>
            )}
          </div>
        </div>
      </div>

      <div className="grid-2" style={{ marginBottom: '0.85rem' }}>
        <div>
          <strong>Warning Signs</strong>
          <div className="pill-list">
            {report.warning_signs.length > 0 ? (
              report.warning_signs.map((w, i) => (
                <span key={i} className="badge badge-critical">
                  {w}
                </span>
              ))
            ) : (
              <span className="muted">None triggered</span>
            )}
          </div>
        </div>
        <div>
          <strong>Missing Information (Never Assumed Normal)</strong>
          <div className="pill-list">
            {report.missing_information.length > 0 ? (
              report.missing_information.map((m, i) => (
                <span key={i} className="badge badge-warn">
                  {m}
                </span>
              ))
            ) : (
              <span className="muted">Complete</span>
            )}
          </div>
        </div>
      </div>

      <div style={{ marginBottom: '0.85rem' }}>
        <strong>Supporting Approved Protocols (RAG Citations)</strong>
        {report.supporting_protocols.length > 0 ? (
          <ul style={{ margin: '0.35rem 0', paddingLeft: '1.2rem', fontSize: '0.88rem' }}>
            {report.supporting_protocols.map((p, i) => (
              <li key={i}>{p}</li>
            ))}
          </ul>
        ) : (
          <p className="muted">No matching protocols retrieved.</p>
        )}
      </div>

      <div style={{ marginBottom: '0.95rem' }}>
        <strong>Proposed Priority Assessment:</strong>{' '}
        <span className="badge badge-neutral">{report.proposed_priority}</span>
        <p style={{ margin: '0.4rem 0 0', fontSize: '0.9rem' }}>{report.explanation}</p>
      </div>

      {onValidate && report.validation_status === 'pending_human_review' && (
        <div style={{ borderTop: '1px solid #dde4ee', paddingTop: '1rem' }}>
          <h4 style={{ margin: '0 0 0.65rem' }}>Human-in-the-Loop Clinical Validation</h4>
          <div className="field-grid" style={{ marginBottom: '0.75rem' }}>
            <div>
              <label>Clinician ID</label>
              <input value={reviewerId} onChange={(e) => setReviewerId(e.target.value)} />
            </div>
            <div>
              <label>Authorized Role</label>
              <select value={reviewerRole} onChange={(e) => setReviewerRole(e.target.value)}>
                <option value="emergency_physician">Emergency Physician</option>
                <option value="triage_nurse">Triage Nurse</option>
                <option value="charge_nurse">Charge Nurse</option>
                <option value="attending_physician">Attending Physician</option>
              </select>
            </div>
            <div>
              <label>Modified Priority (if Modify)</label>
              <input
                placeholder="e.g. Immediate / ESI-1"
                value={modifiedPriority}
                onChange={(e) => setModifiedPriority(e.target.value)}
              />
            </div>
          </div>
          <div style={{ marginBottom: '0.75rem' }}>
            <label>Clinician Notes / Additional Info Request</label>
            <input
              placeholder="Optional clinical justification or requested vitals..."
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
            />
          </div>
          <div style={{ display: 'flex', gap: '0.55rem', flexWrap: 'wrap' }}>
            <button className="btn btn-success" disabled={validating} onClick={() => submitDecision('Approve')}>
              <CheckCircle2 size={15} /> Approve
            </button>
            <button className="btn btn-warning" disabled={validating} onClick={() => submitDecision('Modify')}>
              <Pencil size={15} /> Modify Priority
            </button>
            <button
              className="btn btn-secondary"
              disabled={validating}
              onClick={() => submitDecision('Request_additional_information')}
            >
              <MessageSquarePlus size={15} /> Request Info
            </button>
            <button className="btn btn-danger" disabled={validating} onClick={() => submitDecision('Reject')}>
              <XCircle size={15} /> Reject
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
