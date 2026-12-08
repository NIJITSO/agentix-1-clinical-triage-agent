import React, { useState } from 'react';
import { Activity, ClipboardList, FileText, LayoutDashboard, Stethoscope } from 'lucide-react';
import { ClinicalReport } from './pages/ClinicalReport';
import { Dashboard } from './pages/Dashboard';
import { PatientIntake } from './pages/PatientIntake';
import { TriageResults } from './pages/TriageResults';
import type { TriageEncounterResult } from './types';

type PageTab = 'dashboard' | 'intake' | 'results' | 'report';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<PageTab>('intake');
  const [selectedEncounter, setSelectedEncounter] = useState<TriageEncounterResult | null>(null);

  const handleIntakeComplete = (result: TriageEncounterResult) => {
    setSelectedEncounter(result);
    setActiveTab('results');
  };

  const handleSelectEncounter = (encounter: TriageEncounterResult) => {
    setSelectedEncounter(encounter);
    setActiveTab('results');
  };

  return (
    <div className="app-shell">
      <div className="prototype-banner">
        <span>
          <strong>CLINICAL DECISION-SUPPORT PROTOTYPE:</strong> Agentix_1 assists emergency department workflows under mandatory clinician oversight.
        </span>
        <span>Human-in-the-Loop Validation Required</span>
      </div>

      <header className="topbar">
        <div className="brand">
          <Stethoscope size={24} color="#0f4c81" />
          <div>
            <h1>Agentix_1 — EmergencyTriageAgent</h1>
            <span>Single-Orchestrator Multimodal Clinical Decision Support</span>
          </div>
        </div>

        <nav className="nav-tabs">
          <button
            className={`nav-btn ${activeTab === 'dashboard' ? 'active' : ''}`}
            onClick={() => setActiveTab('dashboard')}
          >
            <LayoutDashboard size={15} /> Dashboard
          </button>
          <button
            className={`nav-btn ${activeTab === 'intake' ? 'active' : ''}`}
            onClick={() => setActiveTab('intake')}
          >
            <ClipboardList size={15} /> Patient Intake
          </button>
          <button
            className={`nav-btn ${activeTab === 'results' ? 'active' : ''}`}
            onClick={() => setActiveTab('results')}
          >
            <Activity size={15} /> Agent Trace & Alerts
          </button>
          <button
            className={`nav-btn ${activeTab === 'report' ? 'active' : ''}`}
            onClick={() => setActiveTab('report')}
          >
            <FileText size={15} /> Clinical Report & HITL
          </button>
        </nav>
      </header>

      <main className="main-content">
        {activeTab === 'dashboard' && <Dashboard onSelectEncounter={handleSelectEncounter} />}
        {activeTab === 'intake' && <PatientIntake onComplete={handleIntakeComplete} />}
        {activeTab === 'results' && (
          <TriageResults
            encounter={selectedEncounter}
            onOpenReport={() => setActiveTab('report')}
          />
        )}
        {activeTab === 'report' && (
          <ClinicalReport
            encounter={selectedEncounter}
            onUpdated={(updated) => setSelectedEncounter(updated)}
          />
        )}
      </main>
    </div>
  );
};

export default App;
