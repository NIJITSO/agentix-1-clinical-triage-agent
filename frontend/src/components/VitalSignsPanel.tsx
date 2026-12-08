import React from 'react';
import { Activity } from 'lucide-react';
import type { VitalSignsInput } from '../types';

interface VitalSignsPanelProps {
  vitals: VitalSignsInput;
  onChange: (updated: VitalSignsInput) => void;
}

export const VitalSignsPanel: React.FC<VitalSignsPanelProps> = ({ vitals, onChange }) => {
  const parseNum = (raw: string): number | null => {
    if (raw.trim() === '') return null;
    const n = Number(raw);
    return Number.isNaN(n) ? null : n;
  };

  return (
    <div className="card">
      <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
        <Activity size={18} /> Vital Signs (Leave blank if unavailable)
      </h3>
      <div className="field-grid">
        <div>
          <label>Heart Rate (bpm)</label>
          <input
            type="number"
            placeholder="e.g. 115"
            value={vitals.heart_rate ?? ''}
            onChange={(e) => onChange({ ...vitals, heart_rate: parseNum(e.target.value) })}
          />
        </div>
        <div>
          <label>Oxygen Saturation (%)</label>
          <input
            type="number"
            placeholder="e.g. 91"
            value={vitals.oxygen_saturation ?? ''}
            onChange={(e) => onChange({ ...vitals, oxygen_saturation: parseNum(e.target.value) })}
          />
        </div>
        <div>
          <label>Systolic BP (mmHg)</label>
          <input
            type="number"
            placeholder="Unavailable"
            value={vitals.blood_pressure_systolic ?? ''}
            onChange={(e) =>
              onChange({ ...vitals, blood_pressure_systolic: parseNum(e.target.value) })
            }
          />
        </div>
        <div>
          <label>Diastolic BP (mmHg)</label>
          <input
            type="number"
            placeholder="Unavailable"
            value={vitals.blood_pressure_diastolic ?? ''}
            onChange={(e) =>
              onChange({ ...vitals, blood_pressure_diastolic: parseNum(e.target.value) })
            }
          />
        </div>
        <div>
          <label>Temperature (C)</label>
          <input
            type="number"
            step="0.1"
            placeholder="Unavailable"
            value={vitals.body_temperature ?? ''}
            onChange={(e) => onChange({ ...vitals, body_temperature: parseNum(e.target.value) })}
          />
        </div>
        <div>
          <label>Respiratory Rate (/min)</label>
          <input
            type="number"
            placeholder="Unavailable"
            value={vitals.respiratory_rate ?? ''}
            onChange={(e) => onChange({ ...vitals, respiratory_rate: parseNum(e.target.value) })}
          />
        </div>
      </div>
    </div>
  );
};
