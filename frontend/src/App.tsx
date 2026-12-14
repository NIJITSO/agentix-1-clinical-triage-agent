import React, { useCallback, useEffect, useState } from 'react';
import { apiClient } from './api/client';
import { Sidebar, type NavRoute } from './components/Sidebar';
import { TopHeader } from './components/TopHeader';
import { ClinicalReport } from './pages/ClinicalReport';
import { Dashboard } from './pages/Dashboard';
import { ModelStack } from './pages/ModelStack';
import { PatientIntake } from './pages/PatientIntake';
import { SystemActivity } from './pages/SystemActivity';
import { TriageResults } from './pages/TriageResults';
import type { EscalationAlert, HealthStatus, TriageEncounterResult } from './types';

export const App: React.FC = () => {
  const [activeRoute, setActiveRoute] = useState<NavRoute>('intake');
  const [selectedEncounter, setSelectedEncounter] = useState<TriageEncounterResult | null>(null);
  const [encounters, setEncounters] = useState<TriageEncounterResult[]>([]);
  const [alerts, setAlerts] = useState<EscalationAlert[]>([]);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [syncError, setSyncError] = useState<string | null>(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const syncWorkstationData = useCallback(async () => {
    setLoading(true);
    setSyncError(null);
    try {
      const [healthRes, encRes, alertRes] = await Promise.all([
        apiClient.getHealth(),
        apiClient.listEncounters(),
        apiClient.getAlerts(),
      ]);
      setHealth(healthRes);
      setEncounters(encRes.encounters);
      setAlerts(alertRes.alerts);
    } catch (err) {
      setSyncError(err instanceof Error ? err.message : 'Unable to reach Agentix_1 backend');
    } finally {
      setLoading(false);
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

  const handleSelectEncounter = async (encounter: TriageEncounterResult) => {
    try {
      const full = await apiClient.getEncounter(encounter.encounter_id);
      setSelectedEncounter(full);
    } catch {
      setSelectedEncounter(encounter);
    }
    setActiveRoute('results');
  };

  const handleEncounterUpdated = (updated: TriageEncounterResult) => {
    setSelectedEncounter(updated);
    void syncWorkstationData();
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
        activeAlertsCount={alerts.length}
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
              onSelectEncounter={(enc) => void handleSelectEncounter(enc)}
              onStartIntake={() => setActiveRoute('intake')}
            />
          )}

          {activeRoute === 'intake' && <PatientIntake onComplete={handleIntakeComplete} />}

          {activeRoute === 'results' && (
            <TriageResults
              encounter={selectedEncounter}
              onOpenReport={() => setActiveRoute('report')}
              onGoToIntake={() => setActiveRoute('intake')}
              onUpdated={handleEncounterUpdated}
            />
          )}

          {activeRoute === 'report' && (
            <ClinicalReport
              encounter={selectedEncounter}
              onUpdated={handleEncounterUpdated}
              onGoToIntake={() => setActiveRoute('intake')}
            />
          )}

          {activeRoute === 'models' && <ModelStack />}

          {activeRoute === 'activity' && (
            <SystemActivity
              encounter={selectedEncounter}
              alerts={alerts}
              onRefresh={() => void syncWorkstationData()}
            />
          )}
        </main>
      </div>
    </div>
  );
};

export default App;
