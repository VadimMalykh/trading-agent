import Config

if config_env() == :prod do
  database_url =
    System.get_env("DATABASE_URL") ||
      raise """
      environment variable DATABASE_URL is missing.
      For example: ecto://USER:PASS@HOST/DATABASE
      """

  config :fluxtrader, FluxTrader.Repo,
    url: database_url,
    pool_size: String.to_integer(System.get_env("POOL_SIZE") || "10")

  secret_key_base =
    System.get_env("SECRET_KEY_BASE") ||
      raise """
      environment variable SECRET_KEY_BASE is missing.
      You can generate one by calling: mix phx.gen.secret
      """

  host = System.get_env("PHX_HOST") || "example.com"
  port = String.to_integer(System.get_env("PORT") || "4000")

  config :fluxtrader_web, FluxTraderWeb.Endpoint,
    url: [host: host, port: 443, scheme: "https"],
    http: [ip: {0, 0, 0, 0}, port: port],
    secret_key_base: secret_key_base

  # The collector's extra 5m-candle poll for the served bar (collector.ex, M3_5 §4.5);
  # 0 disables it. Pair it with ml_inference's CANDLE_SETTLE_S: 40 s with the poll on,
  # 120 s without.
  config :fluxtrader,
    candle_fast_poll_ms: String.to_integer(System.get_env("CANDLE_FAST_POLL_MS") || "15000")

  config :fluxtrader, :trading,
    # Defaults mirror config.exs; see there for why the position cap tracks the served
    # universe and why min_confidence is 0.0.
    max_positions: String.to_integer(System.get_env("MAX_POSITIONS") || "12"),
    max_position_pct: String.to_float(System.get_env("MAX_POSITION_PCT") || "0.10"),
    max_notional_pct: String.to_float(System.get_env("MAX_NOTIONAL_PCT") || "0.20"),
    # "off" = M3_5 §4.7's served change (the paper policy arm no longer refused for a bad
    # day); set only with the sixth start after its gate passes.
    max_daily_loss_pct:
      (case System.get_env("MAX_DAILY_LOSS_PCT") || "0.05" do
         "off" -> nil
         v -> String.to_float(v)
       end),
    max_leverage: String.to_integer(System.get_env("MAX_LEVERAGE") || "10"),
    min_confidence: String.to_float(System.get_env("MIN_CONFIDENCE") || "0.0"),
    stop_loss_pct: String.to_float(System.get_env("STOP_LOSS_PCT") || "0.02"),
    take_profit_ratio: String.to_float(System.get_env("TAKE_PROFIT_RATIO") || "2.0"),
    leverage: String.to_integer(System.get_env("LEVERAGE") || "5"),
    total_capital: String.to_float(System.get_env("TOTAL_CAPITAL") || "1000.0"),
    # See config.exs: this fallback must never be narrower than what is actually collected.
    whitelist_pairs:
      System.get_env(
        "WHITELIST_PAIRS",
        "BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT," <>
          "XRPUSDT,LINKUSDT,AVAXUSDT,ADAUSDT"
      )
      |> String.split(",", trim: true)
end

# Exchange credentials and the trading mode — every environment except test.
#
# 🔴 Until 2026-09-10 these lived inside the `:prod` block above, while `Dockerfile.app` runs
# the container under MIX_ENV=dev. So `TRADING_MODE`, `BINANCE_API_KEY` and
# `BINANCE_API_SECRET` in the VM's `.env` were never read by the app at all: the mode was
# always config.exs's "simulation" and the credentials were always nil. (`mix flux.fee_tier`
# reads the environment directly, which is why it worked.) Test stays out so that no test
# run can pick up a real key from a developer's shell.
#
# BINANCE_TESTNET=true points every SIGNED call at the USDⓈ-M testnet and the user-data
# stream at its host; market data keeps reading production. BINANCE_TRADE_URL /
# BINANCE_USER_STREAM_HOST override either host explicitly.
if config_env() != :test do
  testnet? = System.get_env("BINANCE_TESTNET", "false") in ~w(true 1 yes)

  config :fluxtrader, :binance,
    api_key: System.get_env("BINANCE_API_KEY"),
    api_secret: System.get_env("BINANCE_API_SECRET"),
    testnet: testnet?,
    trade_url:
      System.get_env("BINANCE_TRADE_URL") ||
        if(testnet?, do: "https://demo-fapi.binance.com", else: "https://fapi.binance.com"),
    user_stream_host:
      System.get_env("BINANCE_USER_STREAM_HOST") ||
        if(testnet?, do: "demo-fstream.binance.com", else: "fstream.binance.com")

  # A blank or unknown value is simulation, not a crash: `.env` on the VM carries an empty
  # `TRADING_MODE=` line, and an executor started in mode "" would match no clause.
  mode =
    case System.get_env("TRADING_MODE", "simulation") do
      m when m in ~w(simulation signal manual auto) ->
        m

      other ->
        IO.warn("ignoring TRADING_MODE=#{inspect(other)}; running in simulation")
        "simulation"
    end

  config :fluxtrader, :trading, mode: mode

  # The real-money micro-pilot (arm `live`, `Trading.LivePilot`, REAL_MONEY_TRACK §7). Off
  # unless LIVE_PILOT says so; a malformed number is the default, never a crash at boot on
  # the collector VM.
  pilot_float = fn name, default ->
    case Float.parse(System.get_env(name, "")) do
      {v, ""} when v > 0 -> v
      _ -> default
    end
  end

  pilot_int = fn name, default ->
    case Integer.parse(System.get_env(name, "")) do
      {v, ""} when v > 0 -> v
      _ -> default
    end
  end

  config :fluxtrader, :live_pilot,
    enabled: System.get_env("LIVE_PILOT", "false") in ~w(true 1 yes),
    capital_usd: pilot_float.("LIVE_PILOT_CAPITAL_USD", 500.0),
    notional_usd: pilot_float.("LIVE_PILOT_NOTIONAL_USD", 100.0),
    leverage: pilot_int.("LIVE_PILOT_LEVERAGE", 1),
    max_positions: pilot_int.("LIVE_PILOT_MAX_POSITIONS", 4),
    daily_loss_usd: pilot_float.("LIVE_PILOT_DAILY_LOSS_USD", 10.0),
    max_total_loss_usd: pilot_float.("LIVE_PILOT_MAX_TOTAL_LOSS_USD", 100.0),
    # The pilot's own stop as a fraction (0.10 = 10 %); unset → RiskManager's STOP_LOSS_PCT.
    # Widened 2026-10-19 after the 2 % stop ate the pilot's edge (REAL_MONEY_TRACK §7).
    stop_pct: pilot_float.("LIVE_PILOT_STOP_PCT", nil),
    # M2 (BOOK_WAVE2_PLAN §M2): the pilot's orders rest at the touch for 60 s, then cross.
    maker_path: System.get_env("LIVE_PILOT_MAKER_PATH", "false") in ~w(true 1 yes)

  # No policy entries for the first minutes of an app start — see `PolicyEngine` init.
  config :fluxtrader, :policy_boot_grace_s, pilot_int.("POLICY_BOOT_GRACE_S", 300)

  # M3_5 §4.4's hold extension (`Policy.extend_hold?/3`). false = the fifth start's rule.
  # Set true only with the sixth start, on Vadim's word after the gate passes.
  config :fluxtrader,
         :policy_hold_extension,
         System.get_env("POLICY_HOLD_EXTENSION", "false") in ~w(true 1 yes)

  # M3_5 §4.6's hour filter (`Policy.entry_hours/0`). false = the fifth start's rule.
  config :fluxtrader,
         :policy_hour_filter,
         System.get_env("POLICY_HOUR_FILTER", "false") in ~w(true 1 yes)

  # M3_5 §4.9's pair filter (`Policy.excluded_pairs/0`). false = today's rule; true only on
  # Vadim's word after R6 passes at the sixth start's reading #4.
  config :fluxtrader,
         :policy_pair_filter,
         System.get_env("POLICY_PAIR_FILTER", "false") in ~w(true 1 yes)

  # M3_5 §4.7's switch, in the environment the VM actually runs.
  #
  # 🔴 Built 2026-11-09 inside the `:prod` block above only, while the container runs under
  # MIX_ENV=dev (the same defect as the credentials, 2026-09-10): `MAX_DAILY_LOSS_PCT=off`
  # in the VM's `.env` was never read, and the sixth start's first deploy (2026-12-10
  # 19:25 UTC) came up with `risk.daily_loss_limit: -50.0`. Read here whenever the variable
  # is set; unset leaves config.exs's 0.05. "off" -> nil = the clause skipped.
  case System.get_env("MAX_DAILY_LOSS_PCT") do
    nil -> :ok
    "" -> :ok
    "off" -> config :fluxtrader, :trading, max_daily_loss_pct: nil
    v -> config :fluxtrader, :trading, max_daily_loss_pct: String.to_float(v)
  end
end

# Magic-link sign-in for the web UI (`FluxTraderWeb.Auth`). On iff AUTH_ALLOWED_EMAILS is
# non-empty: the VM sets it (port 4000 is public there), local compose leaves it unset and the
# UI open. The container runs MIX_ENV=dev, so SECRET_KEY_BASE was never read before (dev.exs
# hard-codes the public dev secret); it is read here now, and Auth refuses every sign-in while
# the secret is still that dev default — a known secret would let anyone forge the session.
if config_env() != :test do
  blank_to_nil = fn name ->
    case System.get_env(name, "") |> String.trim() do
      "" -> nil
      v -> v
    end
  end

  if secret = blank_to_nil.("SECRET_KEY_BASE") do
    config :fluxtrader_web, FluxTraderWeb.Endpoint, secret_key_base: secret
  end

  config :fluxtrader_web, :auth,
    allowed_emails:
      System.get_env("AUTH_ALLOWED_EMAILS", "")
      |> String.split(",", trim: true)
      |> Enum.map(&(&1 |> String.trim() |> String.downcase()))
      |> Enum.reject(&(&1 == "")),
    # Where the mailed link points, e.g. http://34.18.165.230:4000 — never the request's Host.
    base_url: blank_to_nil.("AUTH_BASE_URL"),
    resend_api_key: blank_to_nil.("RESEND_API_KEY"),
    from: blank_to_nil.("AUTH_EMAIL_FROM")
end

# Ecto query logging — every environment, resolved at boot rather than at compile time so
# the always-on VM can flip it with an env var and a restart.
#
# Ecto logs EVERY query at :debug with its parameters interpolated. The collector writes
# ~2.4 rows/s across twelve pairs and `orderbook_levels` carries all 100 book levels in its
# parameters, so on 2026-09-05 this alone produced a 1.1 GB container log in 25 hours. It is
# off by default: the per-insert stream has no diagnostic value on a running collector, and
# a FAILING query still raises and is logged by the caller, so nothing about errors is lost.
#
# Set ECTO_LOG_LEVEL=debug for a local debugging session where you want to see the SQL.
# An unrecognised value falls back to `false` rather than raising: this runs at boot on the
# always-on collector, and a typo in an env var must not be able to take data collection
# down. The warning is the signal that it was ignored.
ecto_log =
  case System.get_env("ECTO_LOG_LEVEL", "false") do
    "false" -> false
    level when level in ~w(debug info notice warning error) -> String.to_existing_atom(level)
    other ->
      IO.warn("ignoring ECTO_LOG_LEVEL=#{inspect(other)}; query logging stays off")
      false
  end

config :fluxtrader, FluxTrader.Repo, log: ecto_log
