import React, { useState } from 'react';
import { CheckCircle2, FileText, MessageSquarePlus, Pencil, XCircle } from 'lucide-react';
import type { ClinicalTriageReport, HumanValidationPayload } from '../types';
import { SafetyStatusBadge, ValidationStatusBadge } from './ui/StatusBadge';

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
  const [reviewerId, setReviewerId] = useState('');
  const [reviewerRole, setReviewerRole] = useState('emergency_physician');
  const [modifiedPriority, setModifiedPriority] = useState('');
  const [notes, setNotes] = useState('');
  const [extraSpo2, setExtraSpo2] = useState('');
  const [extraSbp, setExtraSbp] = useState('');
  const [extraTemp, setExtraTemp] = useState('');
  const [extraRr, setExtraRr] = useState('');
  const [formError, setFormError] = useState<string | null>(null);

  const submitDecision = async (action: HumanValidationPayload['action']) => {
    if (!onValidate) return;
    if (!reviewerId.trim()) {
      setFormError('Clinician / Reviewer ID is required to record an auditable validation decision.');
      return;
    }
    setFormError(null);

    const additionalVitals: Record<string, number | null> = {};
    if (extraSpo2.trim() !== '') additionalVitals.oxygen_saturation = Number(extraSpo2);
    if (extraSbp.trim() !== '') additionalVitals.blood_pressure_systolic = Number(extraSbp);
    if (extraTemp.trim() !== '') additionalVitals.body_temperature = Number(extraTemp);
    if (extraRr.trim() !== '') additionalVitals.respiratory_rate = Number(extraRr);

    await onValidate({
      action,
      reviewer_id: reviewerId.trim(),
      reviewer_role: reviewerRole,
      modified_priority: action === 'Modify' ? modifiedPriority.trim() || 'ESI-1 Immediate' : undefined,
      additional_notes: notes.trim() || undefined,
      additional_vital_signs:
        action === 'Request_additional_information' && Object.keys(additionalVitals).length > 0
          ? additionalVitals
          : undefined,
    });
  };

  const reviewerDecision = report.reviewer_decision;

  return (
    <article className="report-document" aria-labelledby="clinical-report-title">
      {/* Document Header */}
      <div className="report-doc-header">
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <FileText size={16} color="var(--accent-primary)" />
            <h2 id="clinical-report-title" style={{ margin: 0, fontSize: 16, fontWeight: 600 }}>
              Emergency Triage Clinical Assessment Report
            </h2>
          </div>
          <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 6 }}>
            REPORT: {report.report_id} · ENCOUNTER: {report.encounter_id} · PATIENT: {report.patient_id} · GENERATED:{' '}
            {new Date(report.generated_at).toISOString().replace('T', ' ').slice(0, 19)} UTC
          </div>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <SafetyStatusBadge status={report.safety_status} />
          <ValidationStatusBadge status={report.validation_status} />
        </div>
      </div>

      {/* Prototype Notice */}
      <div className="report-doc-section" style={{ background: 'rgba(11, 18, 32, 0.4)', padding: '10px 22px' }}>
        <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
          NOTICE: {report.prototype_notice}
        </span>
      </div>

      {/* Clinical Summary */}
      <div className="report-doc-section">
        <h3 className="section-heading">1. Structured Clinical Summary</h3>
        <p style={{ margin: 0, fontSize: 14, color: 'var(--text-primary)' }}>{report.patient_summary}</p>
        <div style={{ marginTop: 12 }}>
          <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Proposed Priority Classification: </span>
          <span className="status-badge info">{report.proposed_priority}</span>
        </div>
        <p style={{ margin: '10px 0 0', fontSize: 13, color: 'var(--text-secondary)' }}>{report.explanation}</p>
      </div>

      {/* Findings & Risk Indicators */}
      <div className="report-doc-section grid-2">
        <div>
          <h3 className="section-heading">2. Documented Symptoms</h3>
          {report.symptoms.length > 0 ? (
            <div className="tag-list">
              {report.symptoms.map((s, i) => (
                <span key={i} className="tag-item">
                  {s}
                </span>
              ))}
            </div>
          ) : (
            <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>No structured symptoms extracted.</span>
          )}
        </div>

        <div>
          <h3 className="section-heading">3. Objective Vital Observations</h3>
          {report.clinical_observations.length > 0 ? (
            <div className="tag-list">
              {report.clinical_observations.map((o, i) => (
                <span key={i} className="tag-item mono">
                  {o}
                </span>
              ))}
            </div>
          ) : (
            <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>No abnormal vital measurements detected.</span>
          )}
        </div>
      </div>

      {/* Warning Signs & Missing/Conflicting Info */}
      <div className="report-doc-section grid-2">
        <div>
          <h3 className="section-heading">4. Red Flags & Warning Signs</h3>
          {report.warning_signs.length > 0 ? (
            <div className="tag-list">
              {report.warning_signs.map((w, i) => (
                <span key={i} className="status-badge critical">
                  {w}
                </span>
              ))}
            </div>
          ) : (
            <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>None triggered.</span>
          )}
        </div>

        <div>
          <h3 className="section-heading">5. Missing Information (Not Assumed Normal)</h3>
          {report.missing_information.length > 0 ? (
            <div className="tag-list">
              {report.missing_information.map((m, i) => (
                <span key={i} className="status-badge warning">
                  {m}
                </span>
              ))}
            </div>
          ) : (
            <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>All core measurements documented.</span>
          )}
        </div>
      </div>

      {/* Conflicting Findings / Imaging / Tool Failures (when present) */}
      {(report.conflicting_findings.length > 0 ||
        report.image_findings_summary.length > 0 ||
        report.tool_failures.length > 0) && (
        <div className="report-doc-section stack-sm">
          {report.conflicting_findings.length > 0 && (
            <div>
              <h3 className="section-heading">Conflicting Clinical Information</h3>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, color: '#fcd34d' }}>
                {report.conflicting_findings.map((c, i) => (
                  <li key={i}>{c}</li>
                ))}
              </ul>
            </div>
          )}

          {report.image_findings_summary.length > 0 && (
            <div>
              <h3 className="section-heading">Imaging Reference Notes (TOOL_03)</h3>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, color: 'var(--text-secondary)' }}>
                {report.image_findings_summary.map((img, i) => (
                  <li key={i}>{img}</li>
                ))}
              </ul>
            </div>
          )}

          {report.tool_failures.length > 0 && (
            <div>
              <h3 className="section-heading">Disclosed Tool Failures</h3>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, color: '#fca5a5' }}>
                {report.tool_failures.map((err, i) => (
                  <li key={i} className="mono">
                    {err}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {/* Supporting Protocol References */}
      <div className="report-doc-section">
        <h3 className="section-heading">6. Supporting Protocol References (RAG Citations)</h3>
        {report.supporting_protocols.length > 0 ? (
          <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, color: 'var(--text-primary)' }}>
            {report.supporting_protocols.map((p, i) => (
              <li key={i} style={{ marginBottom: 4 }}>
                {p}
              </li>
            ))}
          </ul>
        ) : (
          <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
            No matching protocol documents retrieved.
          </span>
        )}
      </div>

      {/* Recorded Reviewer Decision (Only when genuinely available) */}
      {reviewerDecision && (
        <div className="report-doc-section" style={{ background: 'rgba(16, 26, 42, 0.65)' }}>
          <h3 className="section-heading">7. Recorded Clinician Validation</h3>
          <div className="mono" style={{ fontSize: 12, color: 'var(--text-primary)' }}>
            ACTION: {String(reviewerDecision.action ?? '—')} · REVIEWER: {String(reviewerDecision.reviewer_id ?? '—')} (
            {String(reviewerDecision.reviewer_role ?? '—')})
            {reviewerDecision.decided_at ? ` · AT: ${String(reviewerDecision.decided_at)}` : ''}
          </div>
          {Boolean(reviewerDecision.additional_notes) && (
            <div style={{ marginTop: 6, fontSize: 13, color: 'var(--text-secondary)' }}>
              Notes: {String(reviewerDecision.additional_notes)}
            </div>
          )}
        </div>
      )}

      {/* Mandatory HITL Review Controls */}
      {onValidate && report.validation_status === 'pending_human_review' && (
        <div className="report-doc-section" style={{ background: 'var(--bg-secondary)' }}>
          <h3 className="section-heading">7. Clinician Validation & Sign-Off (Mandatory HITL Gate)</h3>

          {formError && (
            <div className="alert-banner" style={{ marginBottom: 12 }}>
              <span style={{ fontSize: 12.5, color: '#fca5a5' }}>{formError}</span>
            </div>
          )}

          <div className="stack-md">
            <div className="grid-3">
              <div>
                <label className="field-label" htmlFor="hitl-reviewer-id">
                  <span>Clinician ID *</span>
                  <span className="field-hint">REQUIRED</span>
                </label>
                <input
                  id="hitl-reviewer-id"
                  className="input mono"
                  placeholder="e.g. DR-NAFII-01"
                  value={reviewerId}
                  onChange={(e) => setReviewerId(e.target.value)}
                />
              </div>

              <div>
                <label className="field-label" htmlFor="hitl-reviewer-role">
                  <span>Authorized Role</span>
                </label>
                <select
                  id="hitl-reviewer-role"
                  className="select"
                  value={reviewerRole}
                  onChange={(e) => setReviewerRole(e.target.value)}
                >
                  <option value="emergency_physician">emergency_physician</option>
                  <option value="triage_nurse">triage_nurse</option>
                  <option value="charge_nurse">charge_nurse</option>
                  <option value="attending_physician">attending_physician</option>
                  <option value="clinician">clinician</option>
                </select>
              </div>

              <div>
                <label className="field-label" htmlFor="hitl-modified-priority">
                  <span>Modified Priority (for Modify)</span>
                </label>
                <input
                  id="hitl-modified-priority"
                  className="input"
                  placeholder="e.g. ESI-1 Immediate"
                  value={modifiedPriority}
                  onChange={(e) => setModifiedPriority(e.target.value)}
                />
              </div>
            </div>

            <div>
              <label className="field-label" htmlFor="hitl-notes">
                <span>Clinical Justification / Additional Info Notes</span>
              </label>
              <input
                id="hitl-notes"
                className="input"
                placeholder="Enter validation rationale or follow-up clinical notes..."
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
              />
            </div>

            <div>
              <div className="field-label">
                <span>Optional Additional Vitals (used with Request Additional Info loop-back)</span>
              </div>
              <div className="grid-4">
                <input
                  type="number"
                  className="input mono tabular"
                  placeholder="SpO2 (%)"
                  value={extraSpo2}
                  onChange={(e) => setExtraSpo2(e.target.value)}
                />
                <input
                  type="number"
                  className="input mono tabular"
                  placeholder="Systolic BP (mmHg)"
                  value={extraSbp}
                  onChange={(e) => setExtraSbp(e.target.value)}
                />
                <input
                  type="number"
                  step="0.1"
                  className="input mono tabular"
                  placeholder="Temp (°C)"
                  value={extraTemp}
                  onChange={(e) => setExtraTemp(e.target.value)}
                />
                <input
                  type="number"
                  className="input mono tabular"
                  placeholder="Resp Rate (/min)"
                  value={extraRr}
                  onChange={(e) => setExtraRr(e.target.value)}
                />
              </div>
            </div>

            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn btn-success"
                disabled={validating}
                onClick={() => submitDecision('Approve')}
              >
                <CheckCircle2 size={14} /> Approve Assessment
              </button>
              <button
                type="button"
                className="btn btn-warning"
                disabled={validating}
                onClick={() => submitDecision('Modify')}
              >
                <Pencil size={14} /> Modify Priority
              </button>
              <button
                type="button"
                className="btn"
                disabled={validating}
                onClick={() => submitDecision('Request_additional_information')}
              >
                <MessageSquarePlus size={14} /> Request Additional Info
              </button>
              <button
                type="button"
                className="btn btn-danger"
                disabled={validating}
                onClick={() => submitDecision('Reject')}
              >
                <XCircle size={14} /> Reject Assessment
              </button>
            </div>
          </div>
        </div>
      )}
    </article>
  );
};
