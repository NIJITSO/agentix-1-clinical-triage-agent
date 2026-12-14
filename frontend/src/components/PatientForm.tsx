import React, { useEffect, useState } from 'react';
import { Paperclip, Play, RotateCcw } from 'lucide-react';
import { apiClient } from '../api/client';
import type { ImageReference, PatientIntakePayload, VitalSignsInput } from '../types';
import { VitalSignsPanel } from './VitalSignsPanel';

interface ScenarioOption {
  id: string;
  patient_id: string;
  label: string;
}

interface PatientFormProps {
  initialData?: PatientIntakePayload;
  submitting: boolean;
  autoRunOnScenario?: boolean;
  onLoadScenario: (scenarioId: string) => Promise<PatientIntakePayload>;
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
  autoRunOnScenario = false,
  onLoadScenario,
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

  const [validationError, setValidationError] = useState<string | null>(null);
  const [scenarios, setScenarios] = useState<ScenarioOption[]>([]);
  const [selectedScenario, setSelectedScenario] = useState<string>('');
  const [imageRef, setImageRef] = useState<ImageReference | null>(null);

  useEffect(() => {
    apiClient
      .listScenarios()
      .then((result) => setScenarios(result.scenarios))
      .catch(() => setScenarios([]));
  }, []);
  const [imageType, setImageType] = useState<ImageReference['image_type']>('X-ray');
  const [uploadingImage, setUploadingImage] = useState(false);
  const [imageError, setImageError] = useState<string | null>(null);

  const handleImageChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setUploadingImage(true);
    setImageError(null);
    try {
      const uploaded = await apiClient.uploadImage(file, imageType);
      setImageRef({
        image_path: uploaded.image_path,
        image_type: uploaded.image_type,
        clinical_context: uploaded.clinical_context ?? undefined,
      });
    } catch (err) {
      setImageRef(null);
      setImageError(err instanceof Error ? err.message : 'Image upload failed');
    } finally {
      setUploadingImage(false);
    }
  };

  const handleLoadScenario = async (scenarioId: string) => {
    if (!scenarioId) return;
    setValidationError(null);
    setSelectedScenario(scenarioId);
    const sample = await onLoadScenario(scenarioId);
    setPatientId(sample.patient_id);
    setAge(sample.age);
    setSex(sample.sex ?? 'M');
    setSymptomsRaw(sample.reported_symptoms.join(', '));
    setDescription(sample.patient_description);
    setNotes(sample.clinical_notes);
    setHistory(sample.medical_history ?? '');
    setVitals(sample.vital_signs);

    // Autonomous intake: the loaded scenario goes straight to the agent.
    if (autoRunOnScenario && !submitting) {
      await onSubmit(sample);
    }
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
    setImageRef(null);
    setImageError(null);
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

    await onSubmit({
      patient_id: patientId.trim(),
      age,
      sex,
      patient_description: description.trim(),
      clinical_notes: notes.trim(),
      medical_history: history.trim(),
      reported_symptoms: symptoms,
      vital_signs: { ...vitals, age },
      image_references: imageRef ? [imageRef] : [],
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
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            <select
              className="select"
              value={selectedScenario}
              onChange={(e) => void handleLoadScenario(e.target.value)}
              disabled={submitting}
              aria-label="Load a pre-defined scenario"
              style={{ minWidth: 260 }}
            >
              <option value="">Load a scenario...</option>
              {scenarios.map((scenario) => (
                <option key={scenario.id} value={scenario.id}>
                  {scenario.label}
                </option>
              ))}
            </select>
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

      {/* Section 3: Optional medical image (TOOL_03) */}
      <section className="panel" aria-labelledby="imaging-heading">
        <div className="panel-header">
          <h2 id="imaging-heading" className="panel-title">
            Medical Image (optional)
          </h2>
          <span className="panel-subtitle">Read by TOOL_03 when the agent needs it</span>
        </div>
        <div className="panel-body stack-md">
          <div className="grid-2">
            <div>
              <label className="field-label" htmlFor="intake-image-type">
                <span>Image type</span>
              </label>
              <select
                id="intake-image-type"
                className="select"
                value={imageType}
                onChange={(e) => setImageType(e.target.value as ImageReference['image_type'])}
              >
                <option value="X-ray">Chest X-ray</option>
                <option value="CT">CT</option>
                <option value="MRI">MRI</option>
                <option value="Other">Other</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="intake-image">
                <span>Attach image</span>
                <span className="field-hint">PNG, JPEG or DICOM</span>
              </label>
              <input
                id="intake-image"
                type="file"
                className="input"
                accept=".png,.jpg,.jpeg,.dcm,.dicom"
                onChange={(e) => void handleImageChange(e)}
                disabled={uploadingImage}
              />
            </div>
          </div>
          {uploadingImage && (
            <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
              <Paperclip size={12} /> Uploading image...
            </div>
          )}
          {imageRef && (
            <div className="status-badge info" style={{ justifySelf: 'start' }}>
              Attached: {imageRef.image_type} · {imageRef.image_path}
            </div>
          )}
          {imageError && (
            <div style={{ fontSize: 12.5, color: '#fca5a5' }}>{imageError}</div>
          )}
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            The image model is advisory. A radiologist must review every finding.
          </div>
        </div>
      </section>

      {/* Section 4: Vital Signs */}
      <VitalSignsPanel vitals={vitals} onChange={setVitals} />

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
          The agent may ask for a missing measurement, then pauses at the mandatory clinician validation checkpoint.
        </span>
        <button type="submit" className="btn btn-primary" disabled={submitting}>
          <Play size={14} /> {submitting ? 'Agent is working... (live steps below)' : 'Run Triage Assessment'}
        </button>
      </div>
    </form>
  );
};
