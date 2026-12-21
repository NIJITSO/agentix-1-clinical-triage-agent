import React, { useCallback, useEffect, useRef, useState } from 'react';
import { apiClient } from './api/client';
import { Sidebar, type NavRoute } from './components/Sidebar';
import { TopHeader } from './components/TopHeader';
import { ClinicalReport } from './pages/ClinicalReport';
import { Dashboard } from './pages/Dashboard';
import { ModelStack } from './pages/ModelStack';
import { PatientIntake } from './pages/PatientIntake';
import { SystemActivity } from './pages/SystemActivity';
import { TriageResults } from './pages/TriageResults';
import type { EscalationAlert, HealthStatus, TriageCompletion, TriageEncounterResult } from './types';

export const App: React.FC = () => {
  const [activeRoute, setActiveRoute] = useState<NavRoute>('intake');
  const [selectedEncounter, setSelectedEncounter] = useState<TriageEncounterResult | null>(null);
  const [encounters, setEncounters] = useState<TriageEncounterResult[]>([]);
  const [alerts, setAlerts] = useState<EscalationAlert[]>([]);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [syncError, setSyncError] = useState<string | null>(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const latestSync = useRef(0);

  const syncWorkstationData = useCallback(async () => {
    const requestId = ++latestSync.current;
    setLoading(true);
    setSyncError(null);
    try {
      const [, encRes, alertRes] = await Promise.all([
        apiClient.getHealth().then((result) => {
          if (requestId === latestSync.current) setHealth(result);
        }),
        apiClient.listEncounters(),
        apiClient.getAlerts(),
      ]);
      if (requestId !== latestSync.current) return;
      setEncounters(encRes.encounters);
      setAlerts(alertRes.alerts);
    } catch (err) {
      if (requestId === latestSync.current) {
        setSyncError(err instanceof Error ? err.message : 'Unable to reach Agentix_1 backend');
      }
    } finally {
      if (requestId === latestSync.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void syncWorkstationData();
  }, [syncWorkstationData]);

  const handleIntakeComplete = (result: TriageEncounterResult) => {
    setSelectedEncounter(result);
    setActiveRoute('results');
    void syncWorkstationData();
  };

  const handleOpenEncounter = async (encounterId: string) => {
    setSelectedEncounter(await apiClient.getEncounter(encounterId));
    setActiveRoute('results');
  };

  const handleSelectEncounter = async (encounter: TriageEncounterResult) => {
    try {
      await handleOpenEncounter(encounter.encounter_id);
    } catch {
      setSelectedEncounter(encounter);
      setActiveRoute('results');
    }
  };

  const handleEncounterUpdated = (updated: TriageEncounterResult) => {
    setSelectedEncounter(updated);
    if (updated.pending_question) setActiveRoute('results');
    void syncWorkstationData();
  };

  const handleAlertUpdated = (updated: EscalationAlert) => {
    setAlerts((current) => [
      ...current.filter((alert) => alert.audit_reference !== updated.audit_reference),
      updated,
    ].sort((a, b) => Date.parse(b.timestamp) - Date.parse(a.timestamp)));
  };

  const handleTriageCompleted = (completion: TriageCompletion) => {
    setSelectedEncounter((current) => current?.encounter_id === completion.encounter_id
      ? { ...current, triage_completion: completion }
      : current);
    setEncounters((current) => current.filter((encounter) => encounter.encounter_id !== completion.encounter_id));
    void syncWorkstationData();
  };

  const activeEncounter = selectedEncounter && {
    ...selectedEncounter,
    escalation_records: (selectedEncounter.escalation_records ?? []).map(
      (alert) => alerts.find((current) => current.audit_reference === alert.audit_reference) ?? alert,
    ),
  };

  const pendingReviewsCount = encounters.filter(
    (e) => e.validation_status === 'pending_human_review' || e.validation_status === 'additional_info_requested',
  ).length;

  return (
    <div className="workstation-shell">
      <Sidebar
        activeRoute={activeRoute}
        onNavigate={setActiveRoute}
        health={health}
        activeAlertsCount={alerts.filter((alert) => !alert.handoff?.acknowledged_at).length}
        pendingReviewsCount={pendingReviewsCount}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="workstation-main">
        <TopHeader
          activeRoute={activeRoute}
          encounter={selectedEncounter}
          health={health}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          onRefresh={() => void syncWorkstationData()}
          onNewIntake={() => setActiveRoute('intake')}
        />

        <main className="workspace-body">
          {activeRoute === 'dashboard' && (
            <Dashboard
              encounters={encounters}
              alerts={alerts}
              health={health}
              loading={loading}
              error={syncError}
              onRefresh={() => void syncWorkstationData()}
              onAlertUpdated={handleAlertUpdated}
              onSelectEncounter={(enc) => void handleSelectEncounter(enc)}
              onOpenEncounter={handleOpenEncounter}
              onStartIntake={() => setActiveRoute('intake')}
            />
          )}

          {activeRoute === 'intake' && (
            <PatientIntake plannerMode={health?.llm_mode} demoEnabled={health?.demo_enabled === true} onComplete={handleIntakeComplete} />
          )}

          {activeRoute === 'results' && (
            <TriageResults
              encounter={activeEncounter}
              onAlertUpdated={handleAlertUpdated}
              onOpenReport={() => setActiveRoute('report')}
              onGoToIntake={() => setActiveRoute('intake')}
              onUpdated={handleEncounterUpdated}
            />
          )}

          {activeRoute === 'report' && (
            <ClinicalReport
              encounter={activeEncounter}
              onCompleted={handleTriageCompleted}
              onAlertUpdated={handleAlertUpdated}
              onUpdated={handleEncounterUpdated}
              onGoToIntake={() => setActiveRoute('intake')}
            />
          )}

          {activeRoute === 'models' && <ModelStack />}

          {activeRoute === 'activity' && (
            <SystemActivity
              encounter={selectedEncounter}
              alerts={alerts}
              onAlertUpdated={handleAlertUpdated}
              onRefresh={() => void syncWorkstationData()}
            />
          )}
        </main>
      </div>
    </div>
  );
};

export default App;
