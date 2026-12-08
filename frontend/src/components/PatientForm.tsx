import React, { useState } from 'react';
import { Play, Sparkles } from 'lucide-react';
import type { PatientIntakePayload, VitalSignsInput } from '../types';
import { VitalSignsPanel } from './VitalSignsPanel';

interface PatientFormProps {
  initialData?: PatientIntakePayload;
  submitting: boolean;
  onLoadP001: () => Promise<PatientIntakePayload>;
  onSubmit: (payload: PatientIntakePayload) => Promise<void>;
}

const emptyVitals: VitalSignsInput = {
  age: null,
  heart_rate: null,
  blood_pressure_systolic: null,
  blood_pressure_diastolic: null,
  oxygen_saturation: null,
  body_temperature: null,
  respiratory_rate: null,
};

export const PatientForm: React.FC<PatientFormProps> = ({
  initialData,
  submitting,
  onLoadP001,
  onSubmit,
}) => {
  const [patientId, setPatientId] = useState(initialData?.patient_id ?? 'P001');
  const [age, setAge] = useState<number | null>(initialData?.age ?? 58);
  const [sex, setSex] = useState<'F' | 'M' | 'Other' | 'Unknown'>(initialData?.sex ?? 'M');
  const [symptomsRaw, setSymptomsRaw] = useState(
    initialData?.reported_symptoms.join(', ') ?? 'Chest pain, Difficulty breathing'
  );
  const [description, setDescription] = useState(
    initialData?.patient_description ??
      '58-year-old patient with chest pain and difficulty breathing.'
  );
  const [notes, setNotes] = useState(initialData?.clinical_notes ?? '');
  const [history, setHistory] = useState(initialData?.medical_history ?? '');
  const [vitals, setVitals] = useState<VitalSignsInput>(
    initialData?.vital_signs ?? { ...emptyVitals, age: 58, heart_rate: 115, oxygen_saturation: 91 }
  );

  const handleLoadSample = async () => {
    const sample = await onLoadP001();
    setPatientId(sample.patient_id);
    setAge(sample.age);
    setSex(sample.sex ?? 'M');
    setSymptomsRaw(sample.reported_symptoms.join(', '));
    setDescription(sample.patient_description);
    setNotes(sample.clinical_notes);
    setHistory(sample.medical_history ?? '');
    setVitals(sample.vital_signs);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const symptoms = symptomsRaw
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);

    await onSubmit({
      patient_id: patientId.trim() || 'P-ANON',
      age,
      sex,
      patient_description: description,
      clinical_notes: notes,
      medical_history: history,
      reported_symptoms: symptoms,
      vital_signs: { ...vitals, age },
      image_references: [],
    });
  };

  return (
    <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.85rem', flexWrap: 'wrap', gap: '0.5rem' }}>
          <h3 style={{ margin: 0 }}>Patient Intake & Clinical Narrative</h3>
          <button type="button" className="btn btn-secondary" onClick={handleLoadSample}>
            <Sparkles size={15} /> Load Scenario P001
          </button>
        </div>

        <div className="field-grid" style={{ marginBottom: '0.85rem' }}>
          <div>
            <label>Patient ID</label>
            <input value={patientId} onChange={(e) => setPatientId(e.target.value)} required />
          </div>
          <div>
            <label>Age (years)</label>
            <input
              type="number"
              value={age ?? ''}
              onChange={(e) => setAge(e.target.value === '' ? null : Number(e.target.value))}
            />
          </div>
          <div>
            <label>Sex</label>
            <select value={sex} onChange={(e) => setSex(e.target.value as 'F' | 'M' | 'Other' | 'Unknown')}>
              <option value="M">Male</option>
              <option value="F">Female</option>
              <option value="Other">Other</option>
              <option value="Unknown">Unknown</option>
            </select>
          </div>
        </div>

        <div style={{ marginBottom: '0.85rem' }}>
          <label>Reported Symptoms (comma-separated)</label>
          <input
            value={symptomsRaw}
            onChange={(e) => setSymptomsRaw(e.target.value)}
            placeholder="e.g. Chest pain, Difficulty breathing"
          />
        </div>

        <div style={{ marginBottom: '0.85rem' }}>
          <label>Patient Symptom Narrative (for Medical NLP Extractor)</label>
          <textarea
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Describe onset, duration, location, severity..."
          />
        </div>

        <div className="grid-2">
          <div>
            <label>Triage Nurse / Clinical Notes</label>
            <textarea
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Optional triage observations..."
            />
          </div>
          <div>
            <label>Medical History / Medications / Allergies</label>
            <textarea
              value={history}
              onChange={(e) => setHistory(e.target.value)}
              placeholder="Optional known conditions, medications, allergies..."
            />
          </div>
        </div>
      </div>

      <VitalSignsPanel vitals={vitals} onChange={setVitals} />

      <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
        <button type="submit" className="btn btn-primary" disabled={submitting}>
          <Play size={16} /> {submitting ? 'Running EmergencyTriageAgent...' : 'Run Agentic Triage Workflow'}
        </button>
      </div>
    </form>
  );
};
