//! Reusable Nitro enclave proof pool.

use std::{
    fmt,
    future::Future,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use base_proof_host::{Metrics, ProofRunner, ProveOutcome, ProverConfig, ProverError};
use base_proof_primitives::{ProofRequest, ProofResult};
use base_proof_tee_nitro_enclave::{
    EnclaveClient, EnclaveLinkError, EncodedProveRequest, Oracle, PayloadRetention,
    ProveEncodedOutcome,
};
use thiserror::Error;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio_util::sync::CancellationToken;
use tracing::warn;

use super::{
    AfterProveReport, EnclaveStatsTarget, NitroHostError, NitroHostMetrics,
    registration::{RegistrationChecker, RegistrationError},
};

/// Maximum number of concurrent proof requests per enclave.
///
/// Proving is CPU- and memory-intensive. The pool enforces this limit host-side
/// so callers back off or fall back instead of piling requests onto one enclave.
pub const MAX_CONCURRENT_PROOF_REQUESTS_PER_ENCLAVE: usize = 1;

/// Initial cooldown applied to an enclave after it rejects a request with `Busy`.
///
/// Consecutive `Busy` rejections double the cooldown up to [`ENCLAVE_BUSY_MAX_COOLDOWN`].
pub const ENCLAVE_BUSY_INITIAL_COOLDOWN: Duration = Duration::from_secs(15);

/// Maximum cooldown applied to an enclave after repeated `Busy` rejections.
pub const ENCLAVE_BUSY_MAX_COOLDOWN: Duration = Duration::from_secs(300);

/// RAII reservation of one enclave slot in a [`NitroEnclavePool`].
///
/// Acquired before claiming a worker job and handed into [`NitroEnclavePool::prove_with_reservation`]
/// so concurrent claim polls cannot race for the same enclave permit. Dropping the reservation
/// releases the enclave permit automatically.
#[derive(Debug)]
pub struct EnclaveReservation {
    index: usize,
    permit: OwnedSemaphorePermit,
}

impl EnclaveReservation {
    /// Returns the zero-based index of the reserved enclave within its pool.
    #[must_use]
    pub const fn enclave_index(&self) -> usize {
        self.index
    }
}

#[derive(Debug, Default)]
struct BusyState {
    cooldown_until: Option<Instant>,
    consecutive_busy_count: u32,
}

impl BusyState {
    fn is_cooling_down(&self, now: Instant) -> bool {
        self.cooldown_until.is_some_and(|until| until > now)
    }

    fn record_busy(&mut self, now: Instant) -> Duration {
        let exponent = self.consecutive_busy_count.min(31);
        let multiplier = 1u32.checked_shl(exponent).unwrap_or(u32::MAX);
        let cooldown =
            ENCLAVE_BUSY_INITIAL_COOLDOWN.saturating_mul(multiplier).min(ENCLAVE_BUSY_MAX_COOLDOWN);
        self.consecutive_busy_count = self.consecutive_busy_count.saturating_add(1);
        self.cooldown_until = Some(now + cooldown);
        cooldown
    }

    const fn clear(&mut self) {
        self.cooldown_until = None;
        self.consecutive_busy_count = 0;
    }
}

struct EnclaveSlot {
    enclave_client: Arc<EnclaveClient>,
    prove_permit: Arc<Semaphore>,
    stats_target: Arc<EnclaveStatsTarget>,
    busy_state: Mutex<BusyState>,
}

/// Reusable host-side pool for proving through one or more Nitro enclaves.
///
/// The pool owns enclave clients, a shared [`ProofRunner`], per-enclave
/// concurrency permits, per-enclave busy cooldowns, telemetry targets, optional
/// registration checks, and multi-enclave fallback routing.
pub struct NitroEnclavePool {
    runner: ProofRunner,
    enclaves: Vec<EnclaveSlot>,
    checker: Option<Arc<RegistrationChecker>>,
    stats_cancel: CancellationToken,
    preferred_start: AtomicUsize,
}

impl fmt::Debug for NitroEnclavePool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NitroEnclavePool")
            .field("enclave_count", &self.enclaves.len())
            .field("has_registration_checker", &self.checker.is_some())
            .finish()
    }
}

impl Drop for NitroEnclavePool {
    fn drop(&mut self) {
        self.stats_cancel.cancel();
    }
}

impl NitroEnclavePool {
    /// Create a pool with one enclave client.
    pub fn new(config: ProverConfig, enclave_client: Arc<EnclaveClient>) -> Self {
        Self::new_multi(config, vec![enclave_client])
    }

    /// Create a pool with multiple enclave clients.
    ///
    /// # Panics
    ///
    /// Panics if `enclave_clients` is empty.
    pub fn new_multi(config: ProverConfig, enclave_clients: Vec<Arc<EnclaveClient>>) -> Self {
        assert!(!enclave_clients.is_empty(), "at least one enclave client is required");
        let stats_cancel = CancellationToken::new();
        let enclaves = enclave_clients
            .into_iter()
            .enumerate()
            .map(|(enclave_index, enclave_client)| {
                let stats_target =
                    Arc::new(EnclaveStatsTarget::new(enclave_index, Arc::clone(&enclave_client)));
                EnclaveSlot {
                    enclave_client,
                    prove_permit: Arc::new(Semaphore::new(
                        MAX_CONCURRENT_PROOF_REQUESTS_PER_ENCLAVE,
                    )),
                    stats_target,
                    busy_state: Mutex::new(BusyState::default()),
                }
            })
            .collect();

        Self {
            runner: ProofRunner::new(config),
            enclaves,
            checker: None,
            stats_cancel,
            preferred_start: AtomicUsize::new(0),
        }
    }

    /// Attach a registration checker used to select valid enclave signers.
    ///
    /// The checker must have been built from the exact same enclave client `Arc`s
    /// in the same order as this pool. The valid-signer indices returned by
    /// the checker are relative to that list, so accepting a different list
    /// could route proofs to an enclave that was not validated.
    pub fn with_registration_checker(
        mut self,
        checker: Arc<RegistrationChecker>,
    ) -> Result<Self, NitroEnclavePoolError> {
        self.validate_registration_checker(&checker)?;
        self.checker = Some(checker);
        Ok(self)
    }

    /// Returns the configured enclave clients.
    pub fn enclave_clients(&self) -> Vec<Arc<EnclaveClient>> {
        self.enclaves.iter().map(|enclave| Arc::clone(&enclave.enclave_client)).collect()
    }

    /// Returns the shared per-enclave telemetry targets in configured enclave order.
    pub fn stats_targets(&self) -> Vec<Arc<EnclaveStatsTarget>> {
        self.enclaves.iter().map(|enclave| Arc::clone(&enclave.stats_target)).collect()
    }

    /// Cancel any in-flight post-prove enclave stats tasks owned by this pool.
    pub fn cancel_stats(&self) {
        self.stats_cancel.cancel();
    }

    #[cfg(test)]
    pub(crate) fn stats_cancelled(&self) -> bool {
        self.stats_cancel.is_cancelled()
    }

    /// Returns the registration checker if one is configured.
    pub fn registration_checker(&self) -> Option<Arc<RegistrationChecker>> {
        self.checker.as_ref().map(Arc::clone)
    }

    /// Proves one request, reserving an enclave first, building the witness once, and falling back
    /// to other valid enclaves if the selected enclave rejects the request as `Busy`.
    pub async fn prove(&self, request: ProofRequest) -> Result<ProofResult, NitroEnclavePoolError> {
        let l2_block = request.claimed_l2_block_number;
        let Some(reservation) =
            self.try_reserve_enclave().await.map_err(NitroEnclavePoolError::Registration)?
        else {
            warn!(
                l2_block,
                "rejecting proof request: all valid enclaves are already proving or cooling down"
            );
            return Err(NitroEnclavePoolError::Busy);
        };
        self.prove_with_reservation(request, reservation).await
    }

    /// Attempts to reserve one valid, locally available enclave slot.
    ///
    /// Returns `Ok(None)` when every enclave is either holding a permit or in busy cooldown, or
    /// when none of the currently valid enclaves has a free non-cooling-down slot. The returned
    /// [`EnclaveReservation`] holds the slot's concurrency permit until passed to
    /// [`prove_with_reservation`](Self::prove_with_reservation) or dropped.
    pub async fn try_reserve_enclave(
        &self,
    ) -> Result<Option<EnclaveReservation>, RegistrationError> {
        let now = Instant::now();
        let local = self.rotated_indices(|index| self.is_enclave_locally_available(index, now));
        if local.is_empty() {
            return Ok(None);
        }
        let all_local = local.len() == self.enclaves.len();
        self.try_reserve_from_indices(&local, all_local).await
    }

    /// Proves one request using a pre-acquired [`EnclaveReservation`], building the witness once
    /// and falling back to other valid enclaves if the reserved enclave rejects the request as
    /// `Busy`.
    ///
    /// # Panics
    ///
    /// Panics if `reservation` was not acquired from this pool.
    pub async fn prove_with_reservation(
        &self,
        request: ProofRequest,
        reservation: EnclaveReservation,
    ) -> Result<ProofResult, NitroEnclavePoolError> {
        assert!(
            reservation.index < self.enclaves.len()
                && Arc::ptr_eq(
                    reservation.permit.semaphore(),
                    &self.enclaves[reservation.index].prove_permit,
                ),
            "enclave reservation must belong to this pool"
        );
        let l2_block = request.claimed_l2_block_number;
        let outcome = self
            .runner
            .prove_block_with(
                request,
                Oracle::empty(),
                Metrics::PROVER_NITRO,
                |oracle| async move {
                    let encoded = Self::encode_witness(oracle)?;
                    self.dispatch_with_fallback(
                        l2_block,
                        reservation,
                        encoded,
                        |index, payload, retention| async move {
                            self.enclaves[index]
                                .enclave_client
                                .prove_encoded(payload, retention)
                                .await
                                .map_err(NitroHostError::Link)
                        },
                    )
                    .await
                },
            )
            .await
            .map_err(NitroEnclavePoolError::Prover)?;

        match outcome {
            ProveOutcome::Proved(result) => Ok(*result),
            ProveOutcome::Busy => Err(NitroEnclavePoolError::Busy),
        }
    }

    fn encode_witness(witness: Oracle) -> Result<EncodedProveRequest, NitroHostError> {
        let preimages = witness.into_preimages().map_err(NitroHostError::Enclave)?;
        let encoded = EncodedProveRequest::encode(preimages).map_err(NitroHostError::Link)?;
        #[cfg(feature = "metrics")]
        Metrics::witness_size_bytes(Metrics::PROVER_NITRO)
            .record(encoded.total_value_bytes() as f64);
        Ok(encoded)
    }

    fn rotated_indices(&self, predicate: impl Fn(usize) -> bool) -> Vec<usize> {
        let len = self.enclaves.len();
        let start = self.preferred_start.load(Ordering::Relaxed) % len;
        (0..len).map(|offset| (start + offset) % len).filter(|&idx| predicate(idx)).collect()
    }

    async fn try_reserve_from_indices(
        &self,
        indices: &[usize],
        all_local: bool,
    ) -> Result<Option<EnclaveReservation>, RegistrationError> {
        let Some(checker) = &self.checker else {
            return Ok(indices.iter().find_map(|&index| {
                self.try_acquire_slot(index).map(|permit| EnclaveReservation { index, permit })
            }));
        };

        let mut discovered = Vec::new();
        let mut first_rpc_error = None;
        let mut skipped_unavailable = false;

        for &index in indices {
            if !self.is_enclave_locally_available(index, Instant::now()) {
                skipped_unavailable = true;
                continue;
            }
            // Validate before acquiring the permit so a slow L1 RPC never hides an idle slot from
            // another caller.
            match checker.validate_enclave(index).await {
                Ok(_) => {
                    if let Some(permit) = self.try_acquire_slot(index) {
                        return Ok(Some(EnclaveReservation { index, permit }));
                    }
                    skipped_unavailable = true;
                }
                Err(RegistrationError::NotValid { signer }) => {
                    warn!(signer = %signer, index, "signer not valid in TEEProverRegistry");
                    discovered.push(signer);
                }
                Err(RegistrationError::Setup(error)) => {
                    warn!(error = %error, index, "skipping enclave client: key fetch failed");
                }
                Err(error) => {
                    if let RegistrationError::Rpc { signer, .. } = &error {
                        discovered.push(*signer);
                    }
                    warn!(
                        error = %error,
                        index,
                        "L1 RPC failed during validity check, skipping enclave"
                    );
                    first_rpc_error.get_or_insert(error);
                }
            }
        }

        first_rpc_error.map_or_else(
            || {
                if all_local && !skipped_unavailable {
                    Err(RegistrationError::NoValidSigner { signers: discovered })
                } else {
                    Ok(None)
                }
            },
            Err,
        )
    }

    async fn dispatch_with_fallback<F, Fut>(
        &self,
        l2_block: u64,
        initial: EnclaveReservation,
        initial_payload: EncodedProveRequest,
        mut send: F,
    ) -> Result<ProveOutcome<Box<ProofResult>>, NitroHostError>
    where
        F: FnMut(usize, EncodedProveRequest, PayloadRetention) -> Fut,
        Fut: Future<Output = Result<ProveEncodedOutcome, NitroHostError>>,
    {
        let mut current = Some((initial.index, initial.permit, initial_payload));
        let mut tried = Vec::with_capacity(self.enclaves.len());

        while let Some((index, permit, payload)) = current.take() {
            tried.push(index);
            let has_untried_enclaves = tried.len() < self.enclaves.len();
            let retention = if has_untried_enclaves {
                PayloadRetention::RetainForFallback
            } else {
                PayloadRetention::DropAfterWrite
            };
            let mut report = AfterProveReport::new(
                Arc::clone(&self.enclaves[index].stats_target),
                self.stats_cancel.clone(),
            );
            match send(index, payload, retention).await {
                Ok(ProveEncodedOutcome::Proved(result)) => {
                    report.mark_succeeded();
                    drop(report);
                    self.clear_enclave_busy(index);
                    drop(permit);
                    return Ok(ProveOutcome::Proved(result));
                }
                Ok(ProveEncodedOutcome::Busy(retry_payload)) => {
                    drop(report);
                    // Record cooldown before dropping the permit; paired with `try_acquire_slot`
                    // acquiring the semaphore before checking cooldown so concurrent callers cannot
                    // bypass cooldown.
                    let enclave_label = index.to_string();
                    NitroHostMetrics::record_busy_rejection(&enclave_label);
                    let cooldown = self.mark_enclave_busy(index);
                    drop(permit);

                    if !has_untried_enclaves {
                        drop(retry_payload);
                        warn!(
                            l2_block,
                            enclave_index = index,
                            cooldown_secs = cooldown.as_secs(),
                            "enclave returned busy and no other enclaves remain"
                        );
                        return Ok(ProveOutcome::Busy);
                    }

                    // Short-circuit before revalidating so a multi-GiB retry payload is dropped
                    // immediately when no untried enclave is locally free.
                    let now = Instant::now();
                    let untried_local = self.rotated_indices(|candidate| {
                        !tried.contains(&candidate)
                            && self.is_enclave_locally_available(candidate, now)
                    });
                    if untried_local.is_empty() {
                        drop(retry_payload);
                        warn!(
                            l2_block,
                            enclave_index = index,
                            cooldown_secs = cooldown.as_secs(),
                            "enclave returned busy and no untried enclave is locally available"
                        );
                        return Ok(ProveOutcome::Busy);
                    }

                    let Some(retry_payload) = retry_payload else {
                        NitroHostMetrics::record_busy_payload_dropped(&enclave_label);
                        warn!(
                            l2_block,
                            enclave_index = index,
                            cooldown_secs = cooldown.as_secs(),
                            "enclave returned busy after payload was released; skipping fallback"
                        );
                        return Ok(ProveOutcome::Busy);
                    };

                    // Validate then acquire candidates one at a time so we stop at the first valid
                    // fallback without stalling behind a slow sibling or re-querying busy enclaves.
                    let next = match self.try_reserve_from_indices(&untried_local, false).await {
                        Ok(next) => next,
                        Err(error) => {
                            drop(retry_payload);
                            warn!(
                                l2_block,
                                enclave_index = index,
                                error = %error,
                                "failed to revalidate fallback enclaves after busy rejection"
                            );
                            return Ok(ProveOutcome::Busy);
                        }
                    };

                    let Some(next) = next else {
                        drop(retry_payload);
                        warn!(
                            l2_block,
                            enclave_index = index,
                            cooldown_secs = cooldown.as_secs(),
                            "enclave returned busy and no fallback enclave is available"
                        );
                        return Ok(ProveOutcome::Busy);
                    };

                    NitroHostMetrics::record_busy_fallback(&enclave_label);
                    warn!(
                        l2_block,
                        busy_enclave_index = index,
                        fallback_enclave_index = next.index,
                        cooldown_secs = cooldown.as_secs(),
                        "enclave returned busy; falling back to another valid enclave"
                    );
                    current = Some((next.index, next.permit, retry_payload));
                }
                Err(err) => {
                    drop(report);
                    if matches!(err, NitroHostError::Link(EnclaveLinkError::Enclave(_))) {
                        self.clear_enclave_busy(index);
                    }
                    drop(permit);
                    return Err(err);
                }
            }
        }

        Ok(ProveOutcome::Busy)
    }

    fn try_acquire_slot(&self, index: usize) -> Option<OwnedSemaphorePermit> {
        let permit = Arc::clone(&self.enclaves[index].prove_permit).try_acquire_owned().ok()?;
        if self.is_enclave_cooling_down(index, Instant::now()) {
            drop(permit);
            return None;
        }
        Some(permit)
    }

    fn is_enclave_locally_available(&self, index: usize, now: Instant) -> bool {
        self.enclaves[index].prove_permit.available_permits() > 0
            && !self.is_enclave_cooling_down(index, now)
    }

    fn is_enclave_cooling_down(&self, index: usize, now: Instant) -> bool {
        self.enclaves[index]
            .busy_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_cooling_down(now)
    }

    fn mark_enclave_busy(&self, index: usize) -> Duration {
        let now = Instant::now();
        let cooldown = self.enclaves[index]
            .busy_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .record_busy(now);
        let next = (index + 1) % self.enclaves.len();
        self.preferred_start.store(next, Ordering::Relaxed);
        cooldown
    }

    fn clear_enclave_busy(&self, index: usize) {
        self.enclaves[index]
            .busy_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    #[cfg(test)]
    pub(crate) fn acquire_enclave_permit_for_test(&self, index: usize) -> OwnedSemaphorePermit {
        Arc::clone(&self.enclaves[index].prove_permit)
            .try_acquire_owned()
            .expect("enclave permit should be available")
    }

    #[cfg(test)]
    pub(crate) fn mark_enclave_busy_for_test(&self, index: usize) -> Duration {
        self.mark_enclave_busy(index)
    }

    fn validate_registration_checker(
        &self,
        checker: &RegistrationChecker,
    ) -> Result<(), NitroEnclavePoolError> {
        let checker_enclave_clients = checker.enclave_clients();
        let first_mismatch_index =
            (checker_enclave_clients.len() == self.enclaves.len()).then(|| {
                self.enclaves.iter().zip(checker_enclave_clients.iter()).position(
                    |(enclave, checker_enclave_client)| {
                        !Arc::ptr_eq(&enclave.enclave_client, checker_enclave_client)
                    },
                )
            });

        match first_mismatch_index {
            Some(None) => Ok(()),
            Some(Some(index)) => Err(NitroEnclavePoolError::RegistrationCheckerMismatch {
                pool_enclave_client_count: self.enclaves.len(),
                checker_enclave_client_count: checker_enclave_clients.len(),
                first_mismatch_index: Some(index),
            }),
            None => Err(NitroEnclavePoolError::RegistrationCheckerMismatch {
                pool_enclave_client_count: self.enclaves.len(),
                checker_enclave_client_count: checker_enclave_clients.len(),
                first_mismatch_index: None,
            }),
        }
    }
}

/// Error returned by [`NitroEnclavePool`] proof execution.
#[derive(Debug, Error)]
pub enum NitroEnclavePoolError {
    /// Registration checker enclave client list does not match the pool enclave client list.
    #[error(
        "registration checker enclave clients do not match pool enclave clients: pool has \
         {pool_enclave_client_count}, checker has {checker_enclave_client_count}, first mismatch \
         index: {first_mismatch_index:?}"
    )]
    RegistrationCheckerMismatch {
        /// Number of enclave clients configured in the pool.
        pool_enclave_client_count: usize,
        /// Number of enclave clients configured in the registration checker.
        checker_enclave_client_count: usize,
        /// First index with a different enclave client when both lists have equal length.
        first_mismatch_index: Option<usize>,
    },
    /// No valid signer was available or signer validation failed.
    #[error("signer validation failed: {0}")]
    Registration(#[from] RegistrationError),
    /// Every valid enclave is already proving or cooling down after a busy rejection.
    #[error("enclave busy: no enclave capacity currently available")]
    Busy,
    /// Witness generation or enclave proving failed.
    #[error(transparent)]
    Prover(#[from] ProverError<NitroHostError>),
}

impl NitroEnclavePoolError {
    /// Returns true if the pool had no available proof capacity.
    pub const fn is_busy(&self) -> bool {
        matches!(self, Self::Busy)
    }
}

#[cfg(test)]
mod tests {

    use std::sync::atomic::Ordering;

    use alloy_genesis::ChainConfig;
    use base_common_genesis::RollupConfig;
    use base_proof_tee_nitro_enclave::{EnclaveFailure, Server as EnclaveServer};
    #[cfg(feature = "metrics")]
    use metrics_util::debugging::{DebugValue, DebuggingRecorder};
    use tokio::sync::Notify;

    use super::*;
    use crate::test_utils::MockRegistry;

    fn test_prover_config() -> ProverConfig {
        ProverConfig {
            l1_eth_url: "http://127.0.0.1:1".to_string(),
            l2_eth_url: "http://127.0.0.1:1".to_string(),
            l2_node_url: "http://127.0.0.1:1".to_string(),
            l1_beacon_url: "http://127.0.0.1:1".to_string(),
            l2_chain_id: 0,
            rollup_config: RollupConfig::default(),
            l1_config: ChainConfig::default(),
            enable_experimental_witness_endpoint: false,
        }
    }

    fn test_pool() -> NitroEnclavePool {
        let server = Arc::new(EnclaveServer::new_local().unwrap());
        let enclave_client = Arc::new(EnclaveClient::in_process(server));
        NitroEnclavePool::new(test_prover_config(), enclave_client)
    }

    fn multi_pool(count: usize) -> NitroEnclavePool {
        let clients = (0..count)
            .map(|_| {
                Arc::new(EnclaveClient::in_process(Arc::new(EnclaveServer::new_local().unwrap())))
            })
            .collect();
        NitroEnclavePool::new_multi(test_prover_config(), clients)
    }

    async fn signer_for(enclave_client: &EnclaveClient) -> alloy_primitives::Address {
        enclave_client.signer_address().await.unwrap()
    }

    #[tokio::test]
    async fn prove_rejects_concurrent_request_when_permit_held() {
        let pool = test_pool();

        let permit = Arc::clone(&pool.enclaves[0].prove_permit)
            .try_acquire_owned()
            .expect("permit should be available before first acquire");

        assert!(pool.try_reserve_enclave().await.unwrap().is_none());
        let err = pool.prove(ProofRequest::for_tests(600, 30)).await.unwrap_err();
        assert!(matches!(err, NitroEnclavePoolError::Busy));
        assert!(err.is_busy());

        drop(permit);
        assert!(pool.try_reserve_enclave().await.unwrap().is_some());
        assert_eq!(pool.enclaves[0].prove_permit.available_permits(), 1);
    }

    #[tokio::test]
    async fn prove_permit_is_released_when_handle_dropped() {
        let pool = test_pool();

        let reservation = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(reservation.enclave_index(), 0);
        assert_eq!(pool.enclaves[0].prove_permit.available_permits(), 0);

        drop(reservation);
        assert_eq!(
            pool.enclaves[0].prove_permit.available_permits(),
            MAX_CONCURRENT_PROOF_REQUESTS_PER_ENCLAVE,
            "permit must be released when the RAII handle is dropped"
        );
    }

    #[tokio::test]
    async fn prove_permit_is_per_enclave_in_multi_enclave_setup() {
        let pool = multi_pool(2);

        let _held = Arc::clone(&pool.enclaves[0].prove_permit).try_acquire_owned().unwrap();

        assert_eq!(pool.enclaves[1].prove_permit.available_permits(), 1);
        let reservation = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(reservation.enclave_index(), 1);
    }

    #[tokio::test]
    async fn prove_falls_through_to_second_enclave_when_first_is_busy() {
        let s1 = Arc::new(EnclaveServer::new_local().unwrap());
        let s2 = Arc::new(EnclaveServer::new_local().unwrap());
        let t1 = Arc::new(EnclaveClient::in_process(s1));
        let t2 = Arc::new(EnclaveClient::in_process(s2));

        let addr1 = signer_for(&t1).await;
        let addr2 = signer_for(&t2).await;

        let registry = MockRegistry::default();
        for signer in [addr1, addr2] {
            registry.set_signer_validity(signer, Ok(true));
        }

        let checker = Arc::new(
            RegistrationChecker::new(vec![Arc::clone(&t1), Arc::clone(&t2)], registry).unwrap(),
        );

        let pool = NitroEnclavePool::new_multi(
            test_prover_config(),
            vec![Arc::clone(&t1), Arc::clone(&t2)],
        )
        .with_registration_checker(checker)
        .unwrap();

        let _held = Arc::clone(&pool.enclaves[0].prove_permit).try_acquire_owned().unwrap();

        let reservation =
            pool.try_reserve_enclave().await.unwrap().expect("fall-through to enclave[1]");
        assert_eq!(reservation.enclave_index(), 1);
        assert_eq!(pool.enclaves[1].prove_permit.available_permits(), 0);
    }

    #[tokio::test]
    async fn prove_without_registration_checker_falls_through_when_first_is_busy() {
        let pool = multi_pool(2);

        let _held = Arc::clone(&pool.enclaves[0].prove_permit).try_acquire_owned().unwrap();

        let reservation =
            pool.try_reserve_enclave().await.unwrap().expect("fall-through to enclave[1]");
        assert_eq!(reservation.enclave_index(), 1);
        assert_eq!(pool.enclaves[1].prove_permit.available_permits(), 0);
    }

    #[tokio::test]
    async fn try_reserve_enclave_skips_busy_enclave_and_returns_none_when_only_free_enclave_is_invalid()
     {
        let s1 = Arc::new(EnclaveServer::new_local().unwrap());
        let s2 = Arc::new(EnclaveServer::new_local().unwrap());
        let t1 = Arc::new(EnclaveClient::in_process(s1));
        let t2 = Arc::new(EnclaveClient::in_process(s2));

        let addr1 = signer_for(&t1).await;
        let addr2 = signer_for(&t2).await;
        let registry = MockRegistry::default();
        registry.set_signer_validity(addr1, Ok(true));
        registry.set_signer_validity(addr2, Ok(false));

        let checker = Arc::new(
            RegistrationChecker::new(vec![Arc::clone(&t1), Arc::clone(&t2)], registry.clone())
                .unwrap(),
        );
        let pool = NitroEnclavePool::new_multi(
            test_prover_config(),
            vec![Arc::clone(&t1), Arc::clone(&t2)],
        )
        .with_registration_checker(checker)
        .unwrap();

        let _busy = pool.acquire_enclave_permit_for_test(0);
        let calls_before = registry.call_count.load(Ordering::Relaxed);
        assert!(pool.try_reserve_enclave().await.unwrap().is_none());
        assert_eq!(registry.call_count.load(Ordering::Relaxed) - calls_before, 1);
    }

    #[tokio::test]
    async fn try_reserve_enclave_stops_after_first_valid_enclave() {
        let s1 = Arc::new(EnclaveServer::new_local().unwrap());
        let s2 = Arc::new(EnclaveServer::new_local().unwrap());
        let t1 = Arc::new(EnclaveClient::in_process(s1));
        let t2 = Arc::new(EnclaveClient::in_process(s2));

        let addr1 = signer_for(&t1).await;
        let addr2 = signer_for(&t2).await;
        let registry = MockRegistry::default();
        registry.set_signer_validity(addr1, Ok(true));
        registry.set_signer_validity(addr2, Ok(true));

        let checker = Arc::new(
            RegistrationChecker::new(vec![Arc::clone(&t1), Arc::clone(&t2)], registry.clone())
                .unwrap(),
        );
        let pool = NitroEnclavePool::new_multi(
            test_prover_config(),
            vec![Arc::clone(&t1), Arc::clone(&t2)],
        )
        .with_registration_checker(checker)
        .unwrap();

        let calls_before = registry.call_count.load(Ordering::Relaxed);
        let reservation = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(reservation.enclave_index(), 0);
        assert_eq!(
            registry.call_count.load(Ordering::Relaxed) - calls_before,
            1,
            "reservation must stop after validating the first available valid enclave"
        );
    }

    #[tokio::test]
    async fn try_reserve_enclave_keeps_permit_free_during_registration_rpc() {
        let s1 = Arc::new(EnclaveServer::new_local().unwrap());
        let t1 = Arc::new(EnclaveClient::in_process(s1));
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let registry = MockRegistry::new(true);
        registry.set_validity_gate(Arc::clone(&entered), Arc::clone(&release));
        let checker = Arc::new(RegistrationChecker::new(vec![Arc::clone(&t1)], registry).unwrap());
        let pool = Arc::new(
            NitroEnclavePool::new(test_prover_config(), t1)
                .with_registration_checker(checker)
                .unwrap(),
        );

        let reserve_pool = Arc::clone(&pool);
        let reserve_task = tokio::spawn(async move { reserve_pool.try_reserve_enclave().await });
        entered.notified().await;

        // Permit must remain free while the L1 registration check is still in flight.
        assert_eq!(pool.enclaves[0].prove_permit.available_permits(), 1);
        let stolen = pool.acquire_enclave_permit_for_test(0);
        release.notify_one();

        // Once the RPC completes, the slot is already taken so reservation returns None cleanly.
        assert!(reserve_task.await.unwrap().unwrap().is_none());
        drop(stolen);
        assert_eq!(pool.enclaves[0].prove_permit.available_permits(), 1);
    }

    fn dummy_proof_result() -> ProofResult {
        ProofResult::Zk { proof_bytes: vec![1, 2, 3] }
    }

    #[tokio::test]
    async fn dispatch_falls_back_to_second_enclave_and_rotates_preference() {
        let pool = multi_pool(2);
        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(initial.enclave_index(), 0);

        let attempts = Arc::new(Mutex::new(Vec::new()));
        let attempts_ref = Arc::clone(&attempts);
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();

        let outcome = pool
            .dispatch_with_fallback(10, initial, payload, move |idx, req, retention| {
                let attempts_ref = Arc::clone(&attempts_ref);
                async move {
                    attempts_ref.lock().unwrap().push((idx, retention));
                    if idx == 0 {
                        Ok(ProveEncodedOutcome::Busy(Some(req)))
                    } else {
                        Ok(ProveEncodedOutcome::Proved(Box::new(dummy_proof_result())))
                    }
                }
            })
            .await
            .unwrap();

        assert!(matches!(outcome, ProveOutcome::Proved(_)));
        assert_eq!(
            *attempts.lock().unwrap(),
            vec![(0, PayloadRetention::RetainForFallback), (1, PayloadRetention::DropAfterWrite),]
        );
        assert!(pool.is_enclave_cooling_down(0, Instant::now()));
        assert!(!pool.is_enclave_cooling_down(1, Instant::now()));

        // Next reservation should prefer enclave 1.
        let next = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(next.enclave_index(), 1);
    }

    #[tokio::test]
    async fn dispatch_revalidates_fallback_enclaves_and_skips_deregistered_enclave() {
        let s1 = Arc::new(EnclaveServer::new_local().unwrap());
        let s2 = Arc::new(EnclaveServer::new_local().unwrap());
        let t1 = Arc::new(EnclaveClient::in_process(s1));
        let t2 = Arc::new(EnclaveClient::in_process(s2));

        let addr1 = signer_for(&t1).await;
        let addr2 = signer_for(&t2).await;
        let registry = MockRegistry::default();
        registry.set_signer_validity(addr1, Ok(true));
        registry.set_signer_validity(addr2, Ok(true));

        let checker = Arc::new(
            RegistrationChecker::new(vec![Arc::clone(&t1), Arc::clone(&t2)], registry.clone())
                .unwrap(),
        );
        let pool = NitroEnclavePool::new_multi(
            test_prover_config(),
            vec![Arc::clone(&t1), Arc::clone(&t2)],
        )
        .with_registration_checker(checker)
        .unwrap();

        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(initial.enclave_index(), 0);
        let calls_before_fallback = registry.call_count.load(Ordering::Relaxed);

        // Simulate enclave 1 being deregistered while the witness was being built.
        registry.set_signer_validity(addr2, Ok(false));

        let attempts = Arc::new(Mutex::new(Vec::new()));
        let attempts_ref = Arc::clone(&attempts);
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let outcome = pool
            .dispatch_with_fallback(20, initial, payload, move |idx, req, _| {
                let attempts_ref = Arc::clone(&attempts_ref);
                async move {
                    attempts_ref.lock().unwrap().push(idx);
                    Ok(ProveEncodedOutcome::Busy(Some(req)))
                }
            })
            .await
            .unwrap();

        assert!(matches!(outcome, ProveOutcome::Busy));
        assert_eq!(*attempts.lock().unwrap(), vec![0], "deregistered enclave 1 must not be tried");
        assert_eq!(registry.call_count.load(Ordering::Relaxed) - calls_before_fallback, 1);
    }

    #[tokio::test]
    async fn dispatch_short_circuits_fallback_revalidation_when_no_untried_enclave_is_free() {
        let s1 = Arc::new(EnclaveServer::new_local().unwrap());
        let s2 = Arc::new(EnclaveServer::new_local().unwrap());
        let t1 = Arc::new(EnclaveClient::in_process(s1));
        let t2 = Arc::new(EnclaveClient::in_process(s2));

        let addr1 = signer_for(&t1).await;
        let addr2 = signer_for(&t2).await;
        let registry = MockRegistry::default();
        registry.set_signer_validity(addr1, Ok(true));
        registry.set_signer_validity(addr2, Ok(true));

        let checker = Arc::new(
            RegistrationChecker::new(vec![Arc::clone(&t1), Arc::clone(&t2)], registry.clone())
                .unwrap(),
        );
        let pool = NitroEnclavePool::new_multi(
            test_prover_config(),
            vec![Arc::clone(&t1), Arc::clone(&t2)],
        )
        .with_registration_checker(checker)
        .unwrap();

        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(initial.enclave_index(), 0);
        let _enclave1_busy = pool.acquire_enclave_permit_for_test(1);
        let calls_before_fallback = registry.call_count.load(Ordering::Relaxed);

        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let outcome = pool
            .dispatch_with_fallback(25, initial, payload, move |_, req, _| async move {
                Ok(ProveEncodedOutcome::Busy(Some(req)))
            })
            .await
            .unwrap();

        assert!(matches!(outcome, ProveOutcome::Busy));
        assert_eq!(
            registry.call_count.load(Ordering::Relaxed),
            calls_before_fallback,
            "fallback must not invoke registration RPCs when no untried enclave is locally free"
        );
    }

    #[tokio::test]
    async fn dispatch_returns_busy_without_fallback_when_payload_not_retained() {
        let pool = multi_pool(2);
        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        let call_count = Arc::new(AtomicUsize::new(0));
        let count_ref = Arc::clone(&call_count);
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();

        let outcome = pool
            .dispatch_with_fallback(30, initial, payload, move |_, _, _| {
                let count_ref = Arc::clone(&count_ref);
                async move {
                    count_ref.fetch_add(1, Ordering::SeqCst);
                    Ok(ProveEncodedOutcome::Busy(None))
                }
            })
            .await
            .unwrap();

        assert!(matches!(outcome, ProveOutcome::Busy));
        assert_eq!(call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn dispatch_single_enclave_uses_drop_after_write_retention() {
        let pool = test_pool();
        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        let observed = Arc::new(Mutex::new(None));
        let observed_ref = Arc::clone(&observed);
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();

        let outcome = pool
            .dispatch_with_fallback(35, initial, payload, move |_, _, retention| {
                let observed_ref = Arc::clone(&observed_ref);
                async move {
                    *observed_ref.lock().unwrap() = Some(retention);
                    Ok(ProveEncodedOutcome::Busy(None))
                }
            })
            .await
            .unwrap();

        assert!(matches!(outcome, ProveOutcome::Busy));
        assert_eq!(*observed.lock().unwrap(), Some(PayloadRetention::DropAfterWrite));
    }

    #[tokio::test]
    async fn dispatch_fallback_spawns_after_prove_stats_for_both_busy_and_fallback_enclaves() {
        let pool = multi_pool(2);
        let target0 = Arc::clone(&pool.enclaves[0].stats_target);
        let target1 = Arc::clone(&pool.enclaves[1].stats_target);
        assert!(!target0.seen_success().await);
        assert!(!target1.seen_success().await);

        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let outcome = pool
            .dispatch_with_fallback(40, initial, payload, |idx, req, _| async move {
                if idx == 0 {
                    Ok(ProveEncodedOutcome::Busy(Some(req)))
                } else {
                    Ok(ProveEncodedOutcome::Proved(Box::new(dummy_proof_result())))
                }
            })
            .await
            .unwrap();
        assert!(matches!(outcome, ProveOutcome::Proved(_)));

        tokio::time::timeout(Duration::from_secs(1), async {
            while !target0.seen_success().await
                || !target1.seen_success().await
                || target0.after_prove_available_permits() == 0
                || target1.after_prove_available_permits() == 0
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("after-prove stats polls should complete for both enclaves");
        assert!(target0.seen_success().await);
        assert!(target1.seen_success().await);
    }

    #[tokio::test]
    async fn try_acquire_slot_observes_cooldown_recorded_before_permit_drop() {
        let pool = Arc::new(test_pool());
        let permit = pool.acquire_enclave_permit_for_test(0);
        assert!(pool.try_acquire_slot(0).is_none());
        pool.mark_enclave_busy(0);
        drop(permit);
        assert!(pool.try_acquire_slot(0).is_none());
        assert_eq!(pool.enclaves[0].prove_permit.available_permits(), 1);
    }

    #[test]
    fn busy_cooldown_doubles_exponentially_until_cap_and_resets_on_clear() {
        let mut state = BusyState::default();
        let now = Instant::now();
        for secs in [15, 30, 60, 120, 240, 300, 300] {
            assert_eq!(state.record_busy(now), Duration::from_secs(secs));
            assert!(state.is_cooling_down(now));
        }
        state.clear();
        assert!(!state.is_cooling_down(now));
        assert_eq!(state.record_busy(now), ENCLAVE_BUSY_INITIAL_COOLDOWN);
    }

    #[tokio::test]
    async fn sparse_valid_candidates_rotate_past_preferred_start() {
        let clients: Vec<Arc<EnclaveClient>> = (0..3)
            .map(|_| {
                Arc::new(EnclaveClient::in_process(Arc::new(EnclaveServer::new_local().unwrap())))
            })
            .collect();
        let registry = MockRegistry::default();
        registry.set_signer_validity(signer_for(&clients[0]).await, Ok(true));
        registry.set_signer_validity(signer_for(&clients[1]).await, Ok(false));
        registry.set_signer_validity(signer_for(&clients[2]).await, Ok(true));

        let checker = Arc::new(RegistrationChecker::new(clients.clone(), registry).unwrap());
        let pool = NitroEnclavePool::new_multi(test_prover_config(), clients)
            .with_registration_checker(checker)
            .unwrap();

        pool.preferred_start.store(1, Ordering::Relaxed);
        let first = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(first.enclave_index(), 2);
        let second = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(second.enclave_index(), 0);
        assert!(pool.try_reserve_enclave().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn dispatch_cascades_across_three_enclaves_and_stops_at_first_valid_fallback() {
        let clients: Vec<Arc<EnclaveClient>> = (0..3)
            .map(|_| {
                Arc::new(EnclaveClient::in_process(Arc::new(EnclaveServer::new_local().unwrap())))
            })
            .collect();
        let registry = MockRegistry::default();
        for client in &clients {
            registry.set_signer_validity(signer_for(client).await, Ok(true));
        }
        let checker =
            Arc::new(RegistrationChecker::new(clients.clone(), registry.clone()).unwrap());
        let pool = NitroEnclavePool::new_multi(test_prover_config(), clients)
            .with_registration_checker(checker)
            .unwrap();

        // 1. Single fallback from enclave 0 -> enclave 1 stops without querying enclave 2.
        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(initial.enclave_index(), 0);
        let calls_before = registry.call_count.load(Ordering::Relaxed);
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let outcome = pool
            .dispatch_with_fallback(50, initial, payload, |idx, req, _| async move {
                if idx == 0 {
                    Ok(ProveEncodedOutcome::Busy(Some(req)))
                } else {
                    Ok(ProveEncodedOutcome::Proved(Box::new(dummy_proof_result())))
                }
            })
            .await
            .unwrap();
        assert!(matches!(outcome, ProveOutcome::Proved(_)));
        assert_eq!(
            registry.call_count.load(Ordering::Relaxed) - calls_before,
            1,
            "fallback must stop after validating the first available valid sibling"
        );

        // 2. Cascading fallback across all 3 enclaves: 0 (Busy) -> 1 (Busy) -> 2 (Proved).
        pool.clear_enclave_busy(0);
        pool.preferred_start.store(0, Ordering::Relaxed);
        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(initial.enclave_index(), 0);
        let attempts = Arc::new(Mutex::new(Vec::new()));
        let attempts_ref = Arc::clone(&attempts);
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let outcome = pool
            .dispatch_with_fallback(51, initial, payload, move |idx, req, retention| {
                let attempts_ref = Arc::clone(&attempts_ref);
                async move {
                    attempts_ref.lock().unwrap().push((idx, retention));
                    if idx < 2 {
                        Ok(ProveEncodedOutcome::Busy(Some(req)))
                    } else {
                        Ok(ProveEncodedOutcome::Proved(Box::new(dummy_proof_result())))
                    }
                }
            })
            .await
            .unwrap();
        assert!(matches!(outcome, ProveOutcome::Proved(_)));
        assert_eq!(
            *attempts.lock().unwrap(),
            vec![
                (0, PayloadRetention::RetainForFallback),
                (1, PayloadRetention::RetainForFallback),
                (2, PayloadRetention::DropAfterWrite),
            ]
        );
        assert!(pool.is_enclave_cooling_down(0, Instant::now()));
        assert!(pool.is_enclave_cooling_down(1, Instant::now()));
        assert!(!pool.is_enclave_cooling_down(2, Instant::now()));
        assert_eq!(pool.preferred_start.load(Ordering::Relaxed), 2);
    }

    #[cfg(feature = "metrics")]
    #[tokio::test]
    async fn dispatch_records_busy_fallback_and_payload_dropped_metrics() {
        fn counter_value(
            snapshot: &[(
                metrics_util::CompositeKey,
                Option<metrics::Unit>,
                Option<metrics::SharedString>,
                DebugValue,
            )],
            name: &str,
            enclave: &str,
        ) -> u64 {
            snapshot
                .iter()
                .find_map(|(key, _, _, value)| {
                    if key.key().name() == name
                        && key
                            .key()
                            .labels()
                            .any(|label| label.key() == "enclave" && label.value() == enclave)
                    {
                        match value {
                            DebugValue::Counter(count) => Some(*count),
                            _ => None,
                        }
                    } else {
                        None
                    }
                })
                .unwrap_or(0)
        }

        let recorder = DebuggingRecorder::new();
        let _guard = metrics::set_default_local_recorder(&recorder);

        // 1. Busy rejection with retained payload falls back from enclave 0 to enclave 1.
        let pool = multi_pool(2);
        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let outcome = pool
            .dispatch_with_fallback(60, initial, payload, |idx, req, _| async move {
                if idx == 0 {
                    Ok(ProveEncodedOutcome::Busy(Some(req)))
                } else {
                    Ok(ProveEncodedOutcome::Proved(Box::new(dummy_proof_result())))
                }
            })
            .await
            .unwrap();
        assert!(matches!(outcome, ProveOutcome::Proved(_)));

        // 2. Busy(None) on enclave 1 while enclave 0 is cooling down must NOT increment payload_dropped.
        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(initial.enclave_index(), 1);
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let outcome = pool
            .dispatch_with_fallback(61, initial, payload, |_, _, _| async {
                Ok(ProveEncodedOutcome::Busy(None))
            })
            .await
            .unwrap();
        assert!(matches!(outcome, ProveOutcome::Busy));

        // 3. Busy(None) on enclave 0 while enclave 1 IS locally available DOES increment payload_dropped.
        pool.clear_enclave_busy(0);
        pool.clear_enclave_busy(1);
        pool.preferred_start.store(0, Ordering::Relaxed);
        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        assert_eq!(initial.enclave_index(), 0);
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let outcome = pool
            .dispatch_with_fallback(62, initial, payload, |_, _, _| async {
                Ok(ProveEncodedOutcome::Busy(None))
            })
            .await
            .unwrap();
        assert!(matches!(outcome, ProveOutcome::Busy));

        // 4. Single-enclave Busy(None) must NOT increment payload_dropped.
        let single = test_pool();
        let initial = single.try_reserve_enclave().await.unwrap().unwrap();
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let outcome = single
            .dispatch_with_fallback(63, initial, payload, |_, _, _| async {
                Ok(ProveEncodedOutcome::Busy(None))
            })
            .await
            .unwrap();
        assert!(matches!(outcome, ProveOutcome::Busy));

        let snapshot = recorder.snapshotter().snapshot().into_vec();
        assert_eq!(
            counter_value(
                &snapshot,
                "base_proof_tee_nitro_host.enclave_busy_rejections_total",
                "0"
            ),
            3
        );
        assert_eq!(
            counter_value(&snapshot, "base_proof_tee_nitro_host.enclave_busy_fallbacks_total", "0"),
            1
        );
        assert_eq!(
            counter_value(
                &snapshot,
                "base_proof_tee_nitro_host.enclave_busy_payload_dropped_total",
                "0",
            ),
            1
        );
        assert_eq!(
            counter_value(
                &snapshot,
                "base_proof_tee_nitro_host.enclave_busy_rejections_total",
                "1"
            ),
            1
        );
        assert_eq!(
            counter_value(&snapshot, "base_proof_tee_nitro_host.enclave_busy_fallbacks_total", "1"),
            0
        );
        assert_eq!(
            counter_value(
                &snapshot,
                "base_proof_tee_nitro_host.enclave_busy_payload_dropped_total",
                "1",
            ),
            0
        );
    }

    #[tokio::test]
    async fn dispatch_real_prove_encoded_surfaces_enclave_error_and_spawns_after_prove_stats() {
        let pool = test_pool();
        let target = Arc::clone(&pool.enclaves[0].stats_target);
        assert!(!target.seen_success().await);

        let initial = pool.try_reserve_enclave().await.unwrap().unwrap();
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let pool_ref = &pool;
        let err = pool
            .dispatch_with_fallback(70, initial, payload, |index, req, retention| async move {
                pool_ref.enclaves[index]
                    .enclave_client
                    .prove_encoded(req, retention)
                    .await
                    .map_err(NitroHostError::Link)
            })
            .await
            .unwrap_err();
        assert!(matches!(err, NitroHostError::Link(EnclaveLinkError::Enclave(_))), "{err:?}");

        tokio::time::timeout(Duration::from_secs(1), async {
            while !target.seen_success().await || target.after_prove_available_permits() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("after-prove stats poll should complete");
        assert!(target.seen_success().await);

        pool.cancel_stats();
        assert!(pool.stats_cancelled());
    }

    #[tokio::test]
    async fn dispatch_clears_busy_on_proved_and_enclave_error_but_preserves_on_transport_error() {
        let pool = test_pool();
        let expire_cooldown = |pool: &NitroEnclavePool| {
            let mut state = pool.enclaves[0].busy_state.lock().unwrap();
            state.cooldown_until = None;
        };

        // 1. Proved clears consecutive_busy_count so the next Busy starts back at initial cooldown.
        assert_eq!(pool.mark_enclave_busy(0), ENCLAVE_BUSY_INITIAL_COOLDOWN);
        expire_cooldown(&pool);
        let res = pool.try_reserve_enclave().await.unwrap().unwrap();
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let outcome = pool
            .dispatch_with_fallback(1, res, payload, |_, _, _| async {
                Ok(ProveEncodedOutcome::Proved(Box::new(dummy_proof_result())))
            })
            .await
            .unwrap();
        assert!(matches!(outcome, ProveOutcome::Proved(_)));
        assert_eq!(pool.mark_enclave_busy(0), ENCLAVE_BUSY_INITIAL_COOLDOWN);

        // 2. Non-busy enclave failure also clears consecutive_busy_count.
        expire_cooldown(&pool);
        let res = pool.try_reserve_enclave().await.unwrap().unwrap();
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let err = pool
            .dispatch_with_fallback(2, res, payload, |_, _, _| async {
                Err(NitroHostError::Link(EnclaveLinkError::Enclave(EnclaveFailure::Proof(
                    "bad witness".into(),
                ))))
            })
            .await
            .unwrap_err();
        assert!(matches!(err, NitroHostError::Link(EnclaveLinkError::Enclave(_))));
        assert_eq!(pool.mark_enclave_busy(0), ENCLAVE_BUSY_INITIAL_COOLDOWN);

        // 3. Transport failure preserves consecutive_busy_count so the next Busy doubles to 30s.
        expire_cooldown(&pool);
        let res = pool.try_reserve_enclave().await.unwrap().unwrap();
        let payload = EncodedProveRequest::encode(Vec::new()).unwrap();
        let err = pool
            .dispatch_with_fallback(3, res, payload, |_, _, _| async {
                Err(NitroHostError::Link(EnclaveLinkError::ConnectTimeout))
            })
            .await
            .unwrap_err();
        assert!(matches!(err, NitroHostError::Link(EnclaveLinkError::ConnectTimeout)));
        assert_eq!(pool.mark_enclave_busy(0), ENCLAVE_BUSY_INITIAL_COOLDOWN * 2);
    }

    #[tokio::test]
    async fn with_registration_checker_rejects_extra_checker_enclave_client() {
        let s1 = Arc::new(EnclaveServer::new_local().unwrap());
        let s2 = Arc::new(EnclaveServer::new_local().unwrap());
        let t1 = Arc::new(EnclaveClient::in_process(s1));
        let t2 = Arc::new(EnclaveClient::in_process(s2));
        let registry = MockRegistry::default();
        let checker = Arc::new(
            RegistrationChecker::new(vec![Arc::clone(&t1), Arc::clone(&t2)], registry).unwrap(),
        );
        let pool = NitroEnclavePool::new(test_prover_config(), Arc::clone(&t1));

        let err = pool.with_registration_checker(checker).unwrap_err();
        assert!(matches!(
            err,
            NitroEnclavePoolError::RegistrationCheckerMismatch {
                pool_enclave_client_count: 1,
                checker_enclave_client_count: 2,
                first_mismatch_index: None,
            }
        ));
    }

    #[tokio::test]
    async fn with_registration_checker_rejects_reordered_checker_enclave_clients() {
        let s1 = Arc::new(EnclaveServer::new_local().unwrap());
        let s2 = Arc::new(EnclaveServer::new_local().unwrap());
        let t1 = Arc::new(EnclaveClient::in_process(s1));
        let t2 = Arc::new(EnclaveClient::in_process(s2));
        let registry = MockRegistry::default();
        let checker = Arc::new(
            RegistrationChecker::new(vec![Arc::clone(&t2), Arc::clone(&t1)], registry).unwrap(),
        );
        let pool = NitroEnclavePool::new_multi(
            test_prover_config(),
            vec![Arc::clone(&t1), Arc::clone(&t2)],
        );

        let err = pool.with_registration_checker(checker).unwrap_err();
        assert!(matches!(
            err,
            NitroEnclavePoolError::RegistrationCheckerMismatch {
                pool_enclave_client_count: 2,
                checker_enclave_client_count: 2,
                first_mismatch_index: Some(0),
            }
        ));
    }
}
