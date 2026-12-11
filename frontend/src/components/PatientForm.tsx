import React, { useState } from 'react';
import { FileImage, Play, RotateCcw, Sparkles } from 'lucide-react';
import type { ImageReference, PatientIntakePayload, VitalSignsInput } from '../types';
import { VitalSignsPanel } from './VitalSignsPanel';

interface PatientFormProps {
  initialData?: PatientIntakePayload;
  submitting: boolean;
  onLoadP001: () => Promise<PatientIntakePayload>;
  onSubmit: (payload: PatientIntakePayload) => Promise<void>;
}

const EMPTY_VITALS: VitalSignsInput = {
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
    initialData?.reported_symptoms.join(', ') ?? 'Chest pain, Difficulty breathing',
  );
  const [description, setDescription] = useState(
    initialData?.patient_description ?? '58-year-old patient with chest pain and difficulty breathing.',
  );
  const [notes, setNotes] = useState(initialData?.clinical_notes ?? '');
  const [history, setHistory] = useState(initialData?.medical_history ?? '');
  const [vitals, setVitals] = useState<VitalSignsInput>(
    initialData?.vital_signs ?? { ...EMPTY_VITALS, age: 58, heart_rate: 115, oxygen_saturation: 91 },
  );

  // Optional medical image reference (TOOL_03)
  const [imagePath, setImagePath] = useState('');
  const [imageType, setImageType] = useState<ImageReference['image_type']>('X-ray');
  const [imageContext, setImageContext] = useState('');
  const [validationError, setValidationError] = useState<string | null>(null);

  const handleLoadSample = async () => {
    setValidationError(null);
    const sample = await onLoadP001();
    setPatientId(sample.patient_id);
    setAge(sample.age);
    setSex(sample.sex ?? 'M');
    setSymptomsRaw(sample.reported_symptoms.join(', '));
    setDescription(sample.patient_description);
    setNotes(sample.clinical_notes);
    setHistory(sample.medical_history ?? '');
    setVitals(sample.vital_signs);
    setImagePath('');
    setImageContext('');
  };

  const handleClear = () => {
    setValidationError(null);
    setPatientId('');
    setAge(null);
    setSex('Unknown');
    setSymptomsRaw('');
    setDescription('');
    setNotes('');
    setHistory('');
    setVitals({ ...EMPTY_VITALS });
    setImagePath('');
    setImageContext('');
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!patientId.trim()) {
      setValidationError('Patient ID is required to initialize an encounter.');
      return;
    }
    if (age !== null && (age < 0 || age > 130)) {
      setValidationError('Patient age must be between 0 and 130 years.');
      return;
    }

    const symptoms = symptomsRaw
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);

    const hasAnyVital = Object.entries(vitals).some(
      ([k, v]) => k !== 'age' && k !== 'other_measurements' && v !== null,
    );
    if (!symptoms.length && !description.trim() && !notes.trim() && !hasAnyVital) {
      setValidationError('Provide at least one symptom, clinical narrative, or vital sign measurement.');
      return;
    }

    setValidationError(null);
    const imageRefs: ImageReference[] = imagePath.trim()
      ? [
          {
            image_path: imagePath.trim(),
            image_type: imageType,
            clinical_context: imageContext.trim() || undefined,
          },
        ]
      : [];

    await onSubmit({
      patient_id: patientId.trim(),
      age,
      sex,
      patient_description: description.trim(),
      clinical_notes: notes.trim(),
      medical_history: history.trim(),
      reported_symptoms: symptoms,
      vital_signs: { ...vitals, age },
      image_references: imageRefs,
    });
  };

  return (
    <form onSubmit={handleSubmit} className="stack-md" noValidate>
      {validationError && (
        <div className="alert-banner" role="alert">
          <div style={{ fontWeight: 600, fontSize: 13, color: '#fca5a5' }}>Intake Validation Error</div>
          <div style={{ fontSize: 13, marginTop: 2 }}>{validationError}</div>
        </div>
      )}

      {/* Section 1: Patient Identity & Encounter Details */}
      <section className="panel" aria-labelledby="patient-identity-heading">
        <div className="panel-header">
          <h2 id="patient-identity-heading" className="panel-title">
            Patient & Encounter Context
          </h2>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button type="button" className="btn btn-sm" onClick={handleLoadSample}>
              <Sparkles size={13} /> Load Scenario P001
            </button>
            <button type="button" className="btn btn-sm" onClick={handleClear}>
              <RotateCcw size={13} /> Clear Form
            </button>
          </div>
        </div>

        <div className="panel-body grid-3">
          <div>
            <label className="field-label" htmlFor="intake-patient-id">
              <span>Patient ID *</span>
              <span className="field-hint">REQUIRED</span>
            </label>
            <input
              id="intake-patient-id"
              className="input mono"
              placeholder="e.g. P001"
              value={patientId}
              onChange={(e) => setPatientId(e.target.value)}
              required
            />
          </div>

          <div>
            <label className="field-label" htmlFor="intake-age">
              <span>Age (years)</span>
              {age === null && <span className="field-hint missing">UNAVAILABLE</span>}
            </label>
            <input
              id="intake-age"
              type="number"
              min={0}
              max={130}
              className={`input mono tabular ${age === null ? 'input-warning' : ''}`}
              placeholder="Not recorded"
              value={age ?? ''}
              onChange={(e) => setAge(e.target.value === '' ? null : Number(e.target.value))}
            />
          </div>

          <div>
            <label className="field-label" htmlFor="intake-sex">
              <span>Sex</span>
            </label>
            <select
              id="intake-sex"
              className="select"
              value={sex}
              onChange={(e) => setSex(e.target.value as 'F' | 'M' | 'Other' | 'Unknown')}
            >
              <option value="M">Male</option>
              <option value="F">Female</option>
              <option value="Other">Other</option>
              <option value="Unknown">Unknown</option>
            </select>
          </div>
        </div>
      </section>

      {/* Section 2: Chief Complaint & Clinical History */}
      <section className="panel" aria-labelledby="clinical-narrative-heading">
        <div className="panel-header">
          <h2 id="clinical-narrative-heading" className="panel-title">
            Chief Complaint, Narrative & History
          </h2>
          <span className="panel-subtitle">Processed by TOOL_01 (Medical NLP Extractor)</span>
        </div>

        <div className="panel-body stack-md">
          <div>
            <label className="field-label" htmlFor="intake-symptoms">
              <span>Reported Symptoms (comma-separated)</span>
              <span className="field-hint">STRUCTURED TAGS</span>
            </label>
            <input
              id="intake-symptoms"
              className="input"
              value={symptomsRaw}
              onChange={(e) => setSymptomsRaw(e.target.value)}
              placeholder="e.g. Chest pain, Difficulty breathing"
            />
          </div>

          <div>
            <label className="field-label" htmlFor="intake-description">
              <span>Patient Symptom Narrative</span>
              <span className="field-hint">ONSET / DURATION / NEGATIONS</span>
            </label>
            <textarea
              id="intake-description"
              className="textarea"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Describe chief complaint, onset, duration, anatomical location, and negated symptoms..."
            />
          </div>

          <div className="grid-2">
            <div>
              <label className="field-label" htmlFor="intake-notes">
                <span>Triage Clinician Notes</span>
              </label>
              <textarea
                id="intake-notes"
                className="textarea"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Observed presentation, respiratory effort, mental status..."
              />
            </div>

            <div>
              <label className="field-label" htmlFor="intake-history">
                <span>Medical History, Allergies & Medications</span>
              </label>
              <textarea
                id="intake-history"
                className="textarea"
                value={history}
                onChange={(e) => setHistory(e.target.value)}
                placeholder="e.g. History of hypertension. Takes aspirin. Allergy: penicillin."
              />
            </div>
          </div>
        </div>
      </section>

      {/* Section 3: Vital Signs */}
      <VitalSignsPanel vitals={vitals} onChange={setVitals} />

      {/* Section 4: Optional Medical Image Reference (TOOL_03 MVP) */}
      <section className="panel" aria-labelledby="imaging-ref-heading">
        <div className="panel-header">
          <h2 id="imaging-ref-heading" className="panel-title">
            <FileImage size={15} color="var(--text-secondary)" /> Optional Medical Image Reference (TOOL_03)
          </h2>
          <span className="status-badge">MVP BOUNDARY · DEFERRED IF URGENT</span>
        </div>

        <div className="panel-body stack-sm">
          <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
            Optional server-accessible image reference (`.png`, `.jpg`, `.jpeg`, `.dcm`, `.dicom`). In prototype mode, `TOOL_03` validates format/availability without diagnostic CV inference and is automatically deferred when critical escalation triggers.
          </div>

          <div className="grid-3">
            <div>
              <label className="field-label" htmlFor="intake-image-path">
                <span>Image File Path / Reference</span>
              </label>
              <input
                id="intake-image-path"
                className="input mono"
                value={imagePath}
                onChange={(e) => setImagePath(e.target.value)}
                placeholder="Optional, e.g. chest_xray.dcm"
              />
            </div>
            <div>
              <label className="field-label" htmlFor="intake-image-type">
                <span>Modality</span>
              </label>
              <select
                id="intake-image-type"
                className="select"
                value={imageType}
                onChange={(e) => setImageType(e.target.value as ImageReference['image_type'])}
              >
                <option value="X-ray">X-ray</option>
                <option value="CT">CT</option>
                <option value="MRI">MRI</option>
                <option value="Other">Other</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="intake-image-context">
                <span>Imaging Clinical Context</span>
              </label>
              <input
                id="intake-image-context"
                className="input"
                value={imageContext}
                onChange={(e) => setImageContext(e.target.value)}
                placeholder="Optional clinical indication"
              />
            </div>
          </div>
        </div>
      </section>

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
          Execution pauses at the mandatory Human-in-the-Loop validation checkpoint before final documentation.
        </span>
        <button type="submit" className="btn btn-primary" disabled={submitting}>
          <Play size={14} /> {submitting ? 'Executing Triage Workflow...' : 'Run Triage Assessment'}
        </button>
      </div>
    </form>
  );
};
