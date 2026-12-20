//! Embedded `PostgreSQL` migration runner and baseline helper for `base-prover-service-db`.

use anyhow::{Context, Result, bail};
use sqlx::{Connection, PgPool, migrate::Migrate};
use tracing::info;

/// Embedded `PostgreSQL` migrations for `base-prover-service-db`.
static MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("./migrations");

/// Runs or baselines the embedded `PostgreSQL` migrations for `base-prover-service-db`.
#[derive(Debug, Clone, Copy)]
pub struct ProverServiceMigrator;

impl ProverServiceMigrator {
    /// Returns the sorted list of embedded migration versions.
    pub fn versions() -> Vec<i64> {
        let mut versions: Vec<i64> = MIGRATOR.iter().map(|m| m.version).collect();
        versions.sort_unstable();
        versions
    }

    /// Validates that `version` matches an embedded migration version.
    ///
    /// # Errors
    ///
    /// Returns an error if `version` is not present in the embedded migrations.
    pub fn validate_baseline_version(version: i64) -> Result<()> {
        if MIGRATOR.iter().any(|m| m.version == version) {
            return Ok(());
        }

        let versions = Self::versions();
        let min = versions.first().copied().unwrap_or_default();
        let max = versions.last().copied().unwrap_or_default();
        bail!(
            "unknown migration baseline version {version}; expected an embedded version in [{min}..={max}]"
        );
    }

    /// Applies embedded SQL migrations to the given connection pool.
    ///
    /// Fails fast with an actionable error if the database already contains the `proof_requests`
    /// table without a `_sqlx_migrations` tracking table (for example, databases initialized via
    /// `docker-entrypoint-initdb.d` or manual `psql` scripts).
    ///
    /// # Errors
    ///
    /// Returns an error if the database requires baselining or any migration fails to apply.
    pub async fn run(pool: &PgPool) -> Result<()> {
        let (has_schema, has_sqlx_table): (bool, bool) = sqlx::query_as(
            "SELECT to_regclass('public.proof_requests') IS NOT NULL, \
             to_regclass('public._sqlx_migrations') IS NOT NULL",
        )
        .fetch_one(pool)
        .await
        .context("failed to inspect existing schema state before running migrations")?;

        if has_schema && !has_sqlx_table {
            let latest = Self::versions().last().copied().unwrap_or_default();
            bail!(
                "database already has a proof_requests table but no _sqlx_migrations table \
                 (likely initialized outside sqlx, e.g. docker-entrypoint-initdb.d); \
                 run `base-prover-service migrate --baseline <VERSION>` with the highest \
                 migration already applied (latest embedded version: {latest})"
            );
        }

        info!("running prover-service database migrations");
        MIGRATOR.run(pool).await.context("failed to run database migrations")?;
        info!("prover-service database migrations complete");
        Ok(())
    }

    /// Records embedded migrations up to and including `through_version` as applied in
    /// `_sqlx_migrations` for an already-provisioned database, then applies any newer migrations.
    ///
    /// # Errors
    ///
    /// Returns an error if `through_version` is unknown, if the database has no existing
    /// `proof_requests` table, if `_sqlx_migrations` already contains applied rows, or if any
    /// subsequent migration fails.
    pub async fn baseline(pool: &PgPool, through_version: i64) -> Result<()> {
        Self::validate_baseline_version(through_version)?;

        let mut conn =
            pool.acquire().await.context("failed to acquire database connection for baseline")?;

        conn.lock().await.context("failed to acquire migration advisory lock")?;
        let baseline_result = Self::baseline_locked(&mut conn, through_version).await;
        let unlock_result = conn.unlock().await.context("failed to release migration lock");
        drop(conn);

        baseline_result?;
        unlock_result?;

        Self::run(pool).await
    }

    async fn baseline_locked(conn: &mut sqlx::PgConnection, through_version: i64) -> Result<()> {
        let has_schema: bool =
            sqlx::query_scalar("SELECT to_regclass('public.proof_requests') IS NOT NULL")
                .fetch_one(&mut *conn)
                .await
                .context("failed to check for existing proof_requests table")?;

        if !has_schema {
            bail!(
                "refusing to baseline an empty database without a proof_requests table; \
                 run `base-prover-service migrate` without --baseline instead"
            );
        }

        conn.ensure_migrations_table().await.context("failed to create _sqlx_migrations table")?;

        let applied = conn
            .list_applied_migrations()
            .await
            .context("failed to list existing _sqlx_migrations entries")?;

        if !applied.is_empty() {
            bail!(
                "refusing to baseline: _sqlx_migrations already contains {} applied migration(s); \
                 run `base-prover-service migrate` without --baseline instead",
                applied.len()
            );
        }

        let mut tx =
            conn.begin().await.context("failed to start transaction for migration baseline")?;

        let mut recorded = 0usize;
        for migration in MIGRATOR.iter() {
            if migration.version > through_version {
                continue;
            }
            sqlx::query(
                "INSERT INTO _sqlx_migrations (version, description, success, checksum, execution_time) \
                 VALUES ($1, $2, TRUE, $3, 0)",
            )
            .bind(migration.version)
            .bind(migration.description.as_ref())
            .bind(migration.checksum.as_ref())
            .execute(&mut *tx)
            .await
            .with_context(|| {
                format!("failed to record baseline migration version {}", migration.version)
            })?;
            recorded += 1;
        }

        tx.commit().await.context("failed to commit migration baseline transaction")?;
        info!(through_version, recorded, "recorded baseline entries in _sqlx_migrations");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_migrations_are_non_empty_and_strictly_ascending() {
        let versions = ProverServiceMigrator::versions();
        assert!(!versions.is_empty(), "embedded migrations must not be empty");
        assert_eq!(versions.first().copied(), Some(1));
        assert!(versions.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn validate_baseline_version_accepts_embedded_and_rejects_unknown() {
        let versions = ProverServiceMigrator::versions();
        let latest = *versions.last().expect("at least one embedded migration");

        ProverServiceMigrator::validate_baseline_version(1)
            .expect("version 1 should be a valid baseline");
        ProverServiceMigrator::validate_baseline_version(latest)
            .expect("latest embedded version should be a valid baseline");

        assert!(ProverServiceMigrator::validate_baseline_version(0).is_err());
        assert!(ProverServiceMigrator::validate_baseline_version(-1).is_err());
        assert!(ProverServiceMigrator::validate_baseline_version(latest + 1).is_err());
    }
}
