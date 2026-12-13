import React, { useState } from 'react';
import { HelpCircle, Send, SkipForward } from 'lucide-react';
import type { FollowUpQuestion } from '../types';

const FIELD_LABELS: Record<string, { label: string; unit: string; placeholder: string }> = {
  blood_pressure_systolic: { label: 'Systolic BP', unit: 'mmHg', placeholder: 'e.g. 120' },
  blood_pressure_diastolic: { label: 'Diastolic BP', unit: 'mmHg', placeholder: 'e.g. 80' },
  oxygen_saturation: { label: 'SpO2', unit: '%', placeholder: 'e.g. 96' },
  respiratory_rate: { label: 'Respiratory rate', unit: '/min', placeholder: 'e.g. 18' },
  body_temperature: { label: 'Temperature', unit: '°C', placeholder: 'e.g. 37.2' },
  heart_rate: { label: 'Heart rate', unit: 'bpm', placeholder: 'e.g. 88' },
};

interface FollowUpQuestionCardProps {
  question: FollowUpQuestion;
  submitting: boolean;
  error: string | null;
  onSubmit: (vitalSigns: Record<string, number>) => void;
  onSkip: () => void;
}

export const FollowUpQuestionCard: React.FC<FollowUpQuestionCardProps> = ({
  question,
  submitting,
  error,
  onSubmit,
  onSkip,
}) => {
  const [values, setValues] = useState<Record<string, string>>({});
  const [localError, setLocalError] = useState<string | null>(null);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed: Record<string, number> = {};
    for (const field of question.fields) {
      const raw = (values[field] ?? '').trim();
      if (!raw) continue;
      const numeric = Number(raw);
      if (Number.isNaN(numeric)) {
        setLocalError(`${FIELD_LABELS[field]?.label ?? field} must be a number.`);
        return;
      }
      parsed[field] = numeric;
    }
    if (Object.keys(parsed).length === 0) {
      setLocalError('Enter at least one measurement, or skip the question.');
      return;
    }
    setLocalError(null);
    onSubmit(parsed);
  };

  return (
    <section className="panel" aria-labelledby="follow-up-heading">
      <div className="panel-header">
        <h2 id="follow-up-heading" className="panel-title">
          <HelpCircle size={15} color="var(--accent-primary)" /> Agent Follow-Up Question
        </h2>
        <span className="status-badge warning">AWAITING CLINICIAN ANSWER</span>
      </div>

      <div className="panel-body stack-md">
        <p style={{ margin: 0, fontSize: 14, color: 'var(--text-primary)', fontWeight: 600 }}>
          {question.question}
        </p>
        <p style={{ margin: 0, fontSize: 12.5, color: 'var(--text-secondary)' }}>Why the agent asks: {question.reason}</p>

        {(error || localError) && (
          <div className="alert-banner" role="alert">
            <span style={{ fontSize: 13 }}>{localError ?? error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="stack-sm">
          <div className="grid-2">
            {question.fields.map((field) => {
              const meta = FIELD_LABELS[field] ?? { label: field, unit: '', placeholder: '' };
              return (
                <div key={field}>
                  <label className="field-label" htmlFor={`answer-${field}`}>
                    <span>{meta.label}</span>
                    <span className="field-hint">{meta.unit}</span>
                  </label>
                  <input
                    id={`answer-${field}`}
                    className="input mono tabular"
                    placeholder={meta.placeholder}
                    value={values[field] ?? ''}
                    onChange={(e) => setValues((prev) => ({ ...prev, [field]: e.target.value }))}
                  />
                </div>
              );
            })}
          </div>

          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              <Send size={14} /> {submitting ? 'Reassessing...' : 'Submit Answer & Reassess'}
            </button>
            <button type="button" className="btn btn-sm" onClick={onSkip} disabled={submitting}>
              <SkipForward size={13} /> Skip Question
            </button>
          </div>
        </form>
      </div>
    </section>
  );
};
