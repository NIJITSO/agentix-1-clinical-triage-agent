import React from 'react';
import { Activity } from 'lucide-react';
import type { VitalSignsInput } from '../types';

interface VitalSignsPanelProps {
  vitals: VitalSignsInput;
  onChange: (updated: VitalSignsInput) => void;
}

interface VitalFieldConfig {
  key: keyof Omit<VitalSignsInput, 'age' | 'other_measurements'>;
  label: string;
  unit: string;
  placeholder: string;
  min: number;
  max: number;
  step?: string;
}

const VITAL_FIELDS: VitalFieldConfig[] = [
  { key: 'heart_rate', label: 'Heart Rate', unit: 'bpm', placeholder: 'e.g. 115', min: 20, max: 260 },
  { key: 'oxygen_saturation', label: 'Oxygen Saturation (SpO2)', unit: '%', placeholder: 'e.g. 91', min: 40, max: 100 },
  { key: 'blood_pressure_systolic', label: 'Systolic BP', unit: 'mmHg', placeholder: 'Not recorded', min: 40, max: 280 },
  { key: 'blood_pressure_diastolic', label: 'Diastolic BP', unit: 'mmHg', placeholder: 'Not recorded', min: 20, max: 180 },
  { key: 'body_temperature', label: 'Body Temperature', unit: '°C', placeholder: 'Not recorded', min: 25, max: 45, step: '0.1' },
  { key: 'respiratory_rate', label: 'Respiratory Rate', unit: '/min', placeholder: 'Not recorded', min: 2, max: 70 },
];

export const VitalSignsPanel: React.FC<VitalSignsPanelProps> = ({ vitals, onChange }) => {
  const parseNum = (raw: string): number | null => {
    if (raw.trim() === '') return null;
    const n = Number(raw);
    return Number.isNaN(n) ? null : n;
  };

  const bpInverted =
    vitals.blood_pressure_systolic !== null &&
    vitals.blood_pressure_diastolic !== null &&
    vitals.blood_pressure_diastolic >= vitals.blood_pressure_systolic;

  const missingCount = VITAL_FIELDS.filter((f) => vitals[f.key] === null).length;

  return (
    <section className="panel" aria-labelledby="vitals-heading">
      <div className="panel-header">
        <h2 id="vitals-heading" className="panel-title">
          <Activity size={15} color="var(--accent-primary)" /> Vital Signs Acquisition
        </h2>
        <span className={`status-badge ${missingCount > 0 ? 'warning' : 'success'}`}>
          {missingCount > 0 ? `${missingCount} OF 6 UNAVAILABLE` : 'ALL 6 RECORDED'}
        </span>
      </div>

      <div className="panel-body stack-sm">
        <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
          Leave unmeasured vitals blank. Unavailable fields are transmitted as <span className="mono">null</span> and are never assumed normal.
        </div>

        <div className="grid-3">
          {VITAL_FIELDS.map((field) => {
            const val = vitals[field.key];
            const isMissing = val === null;
            const outOfBounds = val !== null && (val < field.min || val > field.max);

            return (
              <div key={field.key}>
                <label className="field-label" htmlFor={`vital-${field.key}`}>
                  <span>
                    {field.label} <span className="mono" style={{ color: 'var(--text-muted)' }}>({field.unit})</span>
                  </span>
                  {outOfBounds ? (
                    <span className="field-hint invalid">RANGE {field.min}-{field.max}</span>
                  ) : isMissing ? (
                    <span className="field-hint missing">UNAVAILABLE</span>
                  ) : (
                    <span className="field-hint">RECORDED</span>
                  )}
                </label>
                <input
                  id={`vital-${field.key}`}
                  type="number"
                  step={field.step ?? '1'}
                  placeholder={field.placeholder}
                  className={`input mono tabular ${outOfBounds ? 'input-error' : isMissing ? 'input-warning' : ''}`}
                  value={val ?? ''}
                  onChange={(e) => onChange({ ...vitals, [field.key]: parseNum(e.target.value) })}
                />
              </div>
            );
          })}
        </div>

        {bpInverted && (
          <div className="alert-banner warning" role="alert">
            <div style={{ fontSize: 12, fontWeight: 600, color: '#fcd34d' }}>
              Blood Pressure Consistency Warning: Diastolic BP ({vitals.blood_pressure_diastolic} mmHg) is greater than or equal to Systolic BP ({vitals.blood_pressure_systolic} mmHg).
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
