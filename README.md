# symcalc — Python 符号数学计算引擎

一个独立、零第三方依赖的 Python 符号数学项目。表达式使用自定义的不可变 AST 表示，解析后**从不交给 `eval` 或 `exec`**；核心功能没有调用 SymPy、NumPy、SciPy 或其他现成符号数学库。

项目位于工作区的 `symbolic-math-engine/` 目录，与原 C 项目 `slim-data-crypt` 相互独立；原仓库的文件没有改动。

## 快速开始

环境要求：Python 3.10+（本次实际开发与测试环境为 Windows x86_64、Python 3.14.6）。核心只使用 Python 标准库。

```bash
cd symbolic-math-engine

# 运行完整自动化测试
python -m unittest discover -s tests -t . -v

# 重新生成特别测试 A-D 的验证报告
python scripts/run_validation.py
```

Python API 示例：

```python
from symcalc import diff, evaluate, integrate, integrate_definite, parse, simplify, to_string

expr = parse("x^3*sin(x)")
print(to_string(diff(expr, "x", 1)))   # x^3*cos(x) + 3*x^2*sin(x)
print(to_string(diff(expr, "x", 2)))   # -x^3*sin(x) + 6*x^2*cos(x) + 6*x*sin(x)

integrand = parse("sin(x)/(1 + cos(x)^2)")
primitive = integrate(integrand, "x")
print(to_string(primitive))            # -atan(cos(x))
print(integrate_definite(integrand, "x", 0.0, 1.5707963267948966, tol=1e-12))  # 约为 pi/4
```

命令行（CLI）：

```bash
python -m symcalc diff "x^3*sin(x)" --order 2
python -m symcalc integrate "sin(x)/(1+cos(x)^2)"
python -m symcalc definite "sin(x)/(1+cos(x)^2)" --a 0 --b "pi/2" --tol 1e-12 --info
python -m symcalc eval "x^2 + 1" --var x=3
```

`integrate` 命令输出会附加 ` + C`；Python API 的不定积分结果省略积分常数。

## 功能概览

| 模块 | 能力 |
|---|---|
| 词法/语法分析 | 递归下降解析器；`+ - * / ^ **`、括号、一元正负号、右结合幂、隐式乘法、嵌套函数、科学计数法、精确有理数字面量 |
| AST | 不可变 dataclass 节点；遍历、节点计数、自由变量、变量依赖检查 |
| 求值 | IEEE-754 双精度求值；实数域检查；除零、定义域、溢出、非有限结果均显式抛错 |
| 化简/展开 | 精确有理数折叠、合并同类项、合并同底幂、精确特殊值、`abs` 非负化简、`expand`、可回解析的打印器 |
| 符号求导 | 和差积商、链式法则、幂函数（含 `x^x`、`a^x`）、三角/反三角/双曲/指数/对数/根式/`abs`；支持任意阶导数 |
| 符号不定积分 | 线性法则、基本表、线性代换、换元搜索、有理函数部分分式、分部积分、指数×三角公式、二次根式、整数次三角幂与倒数三角；未覆盖时抛 `IntegrationError` |
| 数值定积分 | 自适应 Simpson 积分，带误差估计、细分深度/求值次数上限和诊断信息；不收敛或不可求值时显式抛错 |
| 测试 | 95 个 `unittest` 测试，覆盖优先级、边界、异常、随机表达式、CLI 与安全扫描 |

## 设计架构

### 目录结构

```text
symbolic-math-engine/
├── symcalc/
│   ├── ast.py          # 不可变 AST 节点与遍历/自由变量工具
│   ├── errors.py       # 异常层次
│   ├── lexer.py        # 词法分析器
│   ├── parser.py       # 递归下降解析器
│   ├── printer.py      # 可回解析的表达式打印器
│   ├── simplify.py     # 化简、规范化、精确值折叠、expand
│   ├── eval.py         # AST 直接数值求值、bind
│   ├── calculus.py     # 符号求导
│   ├── substitute.py   # 结构替换
│   ├── rational.py     # 有理函数积分（多项式与部分分式）
│   ├── integration.py  # 不定积分策略调度与其余积分规则
│   ├── numeric.py      # 自适应 Simpson 数值定积分
│   └── __main__.py     # CLI
├── tests/              # 单元测试、随机表达式验证与测试辅助
├── scripts/run_validation.py  # 特别测试 A-D 与报告生成
├── reports/            # 实际运行生成的验证报告与测试输出
├── pyproject.toml
└── README.md
```

### 1. AST 设计

`ast.py` 定义 10 种节点：

- `Number(value: Fraction)`：精确有理数（整数、小数、科学计数法都转为 `Fraction`）
- `Constant(name)`：`pi`、`e`
- `Symbol(name)`：变量
- `Neg`、`Add`、`Sub`、`Mul`、`Div`、`Pow`：一元负号与二元运算
- `Func(name, arg)`：一元函数调用

所有节点都是 `@dataclass(frozen=True, slots=True)`，不可变且可哈希。`children()`、`walk()`、`node_count()` 提供统一遍历；`free_symbols()`、`depends_on()` 用于分析。

解析器输出贴近源语法的原始 AST（保留 `Sub`、`Div`、`Neg`）；`simplify` 将其规范化为只含 `Number/Constant/Symbol/Func/Pow/Mul/Add` 的形式。打印器同时支持原始 AST 和规范化 AST。

### 2. 词法与语法

优先级从高到低：

| 优先级 | 语法 | 结合性 |
|---|---|---|
| 最高 | 数字、常量、变量、`f(...)`、`(...)` | — |
| 3 | `^`、`**`（幂） | 右结合；右侧允许一元正负号（`2^-3`） |
| 2 | 一元 `+`、`-` | 右结合；`-x^2` 解析为 `-(x^2)` |
| 1 | `*`、`/`、隐式乘法 | 左结合 |
| 0 | `+`、`-` | 左结合 |

文法：

```text
expression := term (('+' | '-') term)*
term       := unary (('*' | '/') unary | implicit_factor)*
unary      := ('+' | '-') unary | power
power      := primary (('^' | '**') unary)?
primary    := NUMBER | IDENT '(' expression ')' | CONSTANT | SYMBOL | '(' expression ')'
```

约定与安全限制：

- `sqrt(x)` 解析为 `x^(1/2)`；`log(x)` 是自然对数 `ln(x)` 的别名。
- 函数必须带括号且只接受一个参数；未知函数（如 `foo(x)`）和 `sin x` 都会抛 `ParseError`。
- 隐式乘法：`2x`、`2x^2`、`2sin(x)`、`sin(x)cos(x)`、`(x+1)(x-1)`、`2pi`、`2e` 均可解析。隐式乘法与 `*`/`/` 同级且左结合，因此 `1/2x` 是 `(1/2)*x`。
- 为避免歧义：`x(x+1)` 被视为未知函数而报错，而不是 `x*(x+1)`；`(x+1)2` 和 `2 3` 也不接受。
- 科学计数法：`1e-3`、`2.5E+2` 是指数形式；`2e` 是 `2*e`，但 `2e+3` 会被词法分析为 `2000`（而不是 `2*e + 3`）。
- 输入限制：长度 10,000 字符、5,000 个 token、嵌套深度 200、十进制指数绝对值 10,000，避免病态输入耗尽资源。
- 标识符仅支持 ASCII 字母/数字/下划线；不支持 `π`、`√`、上标等 Unicode 写法。
- 整个项目没有使用 `eval`/`exec` 或 `__import__`；`tests/test_safety.py` 通过静态扫描和 `unittest.mock.patch("builtins.eval"/"builtins.exec")` 验证核心操作不会触发它们。

### 3. 化简与打印

`simplify` 的规范化形式具有确定性的项/因子排序：

- 精确有理数运算：`1/2 + 1/3 -> 5/6`，`4^(1/2) -> 2`，`8^(1/3) -> 2`，`(-2)^3 -> -8`；非完全幂保留符号形式（如 `sqrt(2)`）。
- 合并同类项：`2*x + 3*x -> 5*x`，`x*y + y*x -> 2*x*y`。
- 合并同底幂：`x^2 * x^3 -> x^5`，`x/x -> 1`，`(x+1)^2*(x+1)^-1 -> x+1`。
- 数值系数分配到和式：`2*(x+1) -> 2*x + 2`，`-(x+1) -> -x - 1`。
- 常见恒等式与特殊值：`x+0`、`x*1`、`x^0`、`x^1`、`sin(pi/2)=1`、`cos(pi)=-1`、`ln(e)=1`、`exp(ln(x))=x`、`ln(exp(x))=x`、`abs(x^2+1)=x^2+1` 等。
- 保守处理根式幂：`(x^2)^3 -> x^6`，但 `(x^2)^(1/2)` **不会**错误地化成 `x`，而是保留为 `sqrt(x^2)`。
- 显式零分母在化简阶段就抛 `EvaluationError`（例如 `1/0`、`0/0`、`1/(x-x)`、`0^-1`），不会把 `0/0` 化成 `0`。
- `expand` 分配乘积和非负整数幂（指数上限 64）；`to_string` 输出可被 `parse` 重新解析的字符串，并经过往返测试。

`simplify` 是面向求导/积分需要的轻量规范化器，不是完整 CAS 的规范型：它不会自动通分合并有理式，不会做三角恒等变换、因式分解或有理化。

### 4. 数值求值

`evaluate(expr, env)` 直接递归解释 AST，返回 Python `float`：

- `Number` 精确值转双精度；常量 `pi`/`e` 使用 `math.pi`/`math.e`。
- 变量必须由 `env` 绑定；未知变量、保留名覆盖、非实数/非有限绑定均抛 `EvaluationError`。
- 除零、`0` 的负次幂、负底数非整数次幂、`ln`/`sqrt`/`asin`/`acos` 越出实数域抛 `EvaluationError` 或 `DomainError`。
- 溢出与非有限结果（如 `exp(1000)`、`10^308 * 10^308`）抛 `EvaluationError`，不会返回 `inf`/`nan`。
- 约定：`0^0 = 1`；负底数只允许整数指数（`(-2)^3` 可行，`(-8)^(1/3)` 在实数主值约定下抛 `DomainError`）。
- `bind(expr, "x")` 把单变量表达式绑定为可调用对象，供数值积分使用。

### 5. 符号求导

`diff(expr, var="x", order=1)` / `differentiate` 先化简，再递归应用求导规则，并在每步化简结果：

- 常数、变量、和差、一元负号。
- 乘积法则、商法则（原始 AST 或规范化 AST 均可）。
- 幂法则：
  - 指数不含求导变量：`n*u^(n-1)*u'`；
  - 底数不含求导变量：`a^u * ln(a) * u'`；
  - 两者都依赖变量：`u^v * (v'*ln(u) + v*u'/u)`（例如 `x^x -> x^x*(ln(x)+1)`）；
  - 若底数是 `<= 0` 的常数且指数含变量（如 `(-2)^x`、`0^x`），显式抛 `DifferentiationError`，不返回含 `ln(-2)` 的虚假实值结果。
- 函数链式法则：`sin cos tan asin acos atan sinh cosh tanh exp ln log sqrt abs`。
  - `abs(u)` 的形式导数为 `abs(u)/u * u'`（在 `u != 0` 处有效；`abs(x^2)` 会先化简为 `x^2` 再得 `2*x`）。
- 任意阶：`order=0` 返回化简结果；负阶抛 `ValueError`；非整数阶抛 `TypeError`。

### 6. 符号不定积分

`integrate(expr, var="x")` 返回原函数（省略积分常数）；找不到规则时抛 `IntegrationError`，并在错误信息中给出原表达式、变量和原因。

策略调度顺序：

1. **常数与线性性质**：与变量无关的因子提到积分号外；和式逐项积分；若某一项无法积分，整个积分失败（不返回部分结果）。
2. **基本表**：
   - 线性底数的幂 `(a*x+b)^n`（含 `n=-1` 的对数情形）；
   - 常数正底数的线性指数 `a^(c*x+d)`（含 `e^x`）；
   - 线性自变量的 `sin cos tan sinh cosh tanh exp ln asin acos atan`。
3. **二次根式**：对 `sqrt(Ax^2+Bx+C)` 与 `1/sqrt(Ax^2+Bx+C)`（有理系数）配方，按判别式情形给出 `asin`/`ln` 或 `sqrt ± ln` 公式；例如 `sqrt(1-x^2)`、`1/sqrt(1+x^2)`、`sqrt(x^2-1)`。
4. **有理函数 `rational.py`**：
   - 将表达式转为有理系数多项式比 `P/Q`，先做多项式除法与 GCD 约分；
   - 对 `Q` 做无平方因子分解 `gcd(Q, Q')`，用有理根定理提取线性因子；
   - 对剩余二次因子判断可约性；对剩余四次多项式用 resolvent cubic 尝试分解为两个有理系数二次因子；
   - 对线性/二次不可约因子的任意重数做部分分式分解：构造线性方程组，用精确 `Fraction` 高斯消元求系数；
   - 线性因子积分得到 `ln(abs(x-r))` 或负幂；二次不可约因子配方后用 `atan` 与递推降阶公式处理重数；
   - 若分母留下有理数域上不可约的三次及以上因子，抛内部 `CannotIntegrate`，让其他策略尝试或最终显式失败。
5. **三角幂与倒数三角**：`sin^n`、`cos^n`、`tan^n` 的整数次递推（`2 <= n <= 50`），以及 `1/sin^2`、`1/cos^2`、`1/tan`、`1/sin`、`1/cos`。
6. **指数×三角乘积**：`E(x)*sin(v)` / `E(x)*cos(v)`，其中 `E` 为 `exp(u)` 或正底数 `a^u`、`u,v` 为线性函数，使用待定系数公式。
7. **换元搜索**：枚举表达式中依赖积分变量的非原子子表达式 `g`，计算 `g'`，若 `f/g'` 在把 `g` 替换为临时变量后不再含原变量，则对结果积分再代回。这覆盖 `2x*cos(x^2)`、`x*exp(x^2)`、`x^3/(x^4+1)`、`1/(x*ln(x))`、`ln(x)/x`、`sin(x)/(1+cos^2(x))` 等。
8. **分部积分**：对数/反三角函数（及其正整数次幂）作为 `u`；多项式因子与指数/三角等超越因子乘积时选多项式为 `u`；递归处理余项，带活动集防循环。
9. **展开回退**：若上述均失败且 `expand(expr)` 与原式不同，则尝试对展开后的和式逐项积分（例如 `(sin(x)+cos(x))^2`、`x*exp(x)*sin(x)` 的余项）。
10. 仍无规则则抛 `IntegrationError`。

所有支持分支都由明确的微积分公式构造；测试对每个支持案例在多个采样点数值验证 `F'(x) ≈ f(x)`。运行时不会返回“猜测的原函数”。

### 7. 自适应 Simpson 数值定积分

`numeric.py` 实现：

- `quadrature(f, a, b, tol=1e-10, max_depth=20, max_evaluations=200_000) -> QuadratureResult`
- `adaptive_simpson(f, a, b, ...) -> float`
- `integrate_definite(expr, var, a, b, ...) -> float`

算法：

- 在 `[a,b]` 上计算 Simpson 值 `S(a,b) = (b-a)/6 * (f(a)+4f(m)+f(b))`；
- 递归时把区间二分，计算左右 Simpson 值 `S_left`、`S_right` 及 `delta = S_left + S_right - S(a,b)`；
- 误差估计为 `|delta|/15`，修正值为 `S_left + S_right + delta/15`；
- 若局部误差估计 `<=` 当前分配容差则接受；否则把容差二分后递归；
- 超出 `max_depth` 或总求值次数超过 `max_evaluations` 时抛 `NumericalIntegrationError`，**不会静默返回未达精度的结果**；
- 积分端点或采样点无法求值、返回非有限/复数/非数值时，包装为 `NumericalIntegrationError` 并指出失败点；
- 支持 `a > b`（取负）与 `a == b`（返回 0，不调用 `f`）；不支持无穷区间或端点奇点（如 `∫₀¹ 1/√x dx` 会在 `x=0` 处显式报错）。

`QuadratureResult` 提供 `value`、`estimated_error`、`evaluations`、`max_depth_used`、`converged`。

## 特别测试结果（实际运行）

以下数据来自 2027-01-01 在 Windows x86_64、Python 3.14.6 上实际运行 `python scripts/run_validation.py` 的结果；原始机器可读报告保存在 `reports/special_checks.json` 与 `reports/random_derivative_report.json`。所有特别检查 `all_passed = true`。

### A. `x^3*sin(x)` 的一阶与二阶导数

```text
一阶导数: x^3*cos(x) + 3*x^2*sin(x)
二阶导数: -x^3*sin(x) + 6*x^2*cos(x) + 6*x*sin(x)
```

- 与期望形式化简求差为 `0`；
- 二阶导数与对一阶导数再求导的结果 AST 相等；
- 在 `x = 0.35, 1.1, 1.9, -0.8` 用 Richardson 外推五点中心差分验证：
  - 一阶导数最大绝对误差 `1.162e-12`；
  - 二阶导数最大绝对误差 `1.394e-12`。

### B. `∫₀^(π/2) sin(x)/(1+cos²(x)) dx`

- 符号原函数：`-atan(cos(x))`；
- 求导验证：`simplify(d(-atan(cos(x)))/dx - sin(x)/(1+cos²(x))) == 0`；
- 符号代入：`F(π/2) - F(0) = 0.7853981633974482`，与 `π/4` 的绝对误差 `1.110e-16`；
- 自适应 Simpson（`tol=1e-12`）：
  - 数值 `0.7853981633974481`；
  - 与 `π/4 = 0.7853981633974483` 的绝对误差 `2.220e-16`；
  - 估计误差 `4.222550622235792e-13`；
  - 求值次数 `949`，最大细分深度 `10`，收敛 `True`。

### C. 100 个随机合法表达式的符号求导与数值验证

- 固定随机种子 `20270101`，生成 100 个表达式（100 次生成尝试，0 个因定义域无效被丢弃）；
- 每个表达式先用 `to_string` 打印，再经 `parse` 重新解析并化简，确保语法与打印/解析往返有效；
- 每个表达式在 3 个合法点（共 300 个点）验证符号导数与数值导数（Richardson 外推五点中心差分，`h=2e-3`）；
- 容差：`atol=1e-6`、`rtol=1e-5`；
- 结果：**100/100 通过，300/300 点通过**；
  - 最大绝对误差 `1.417e-7`；
  - 最大相对误差 `4.732e-8`；
  - 平均绝对误差 `7.487e-10`；
  - 验证耗时约 `0.13 s`。
- 完整 100 条表达式、导数、采样点与逐点误差见 `reports/random_derivative_report.json`。

生成器只生成支持语法内的表达式；在进入求导验证前只做“在采样点可求值且有限”的合法性过滤，不对求导结果做筛选。一旦表达式被选中，若验证失败会记录为失败并使测试失败；本次运行无失败。

### D. 运算优先级、括号、负数、嵌套函数与异常输入

脚本中的 42 项专项检查全部通过（42/42），另有完整单元测试覆盖：

- **优先级 11/11**：`2 + 3*4 = 14`、`(2+3)*4 = 20`、`2^3^2 = 512`、`-2^2 = -4`、`(-2)^2 = 4`、`2^-2 = 0.25`、`1-2-3 = -4`、`8/4/2 = 1`、`2*3^2 = 18`、`2^2*3 = 12`、`2+3*4^2 = 50`。
- **括号 5/5**：`(2+3)*(4-1) = 15`、`((2+3)*4-2)/3 = 6`、`2*(3+(4-1)*2) = 18`、`(-(2+3))^2 = 25`、`-(-(-2)) = -2`。
- **负数 7/7**：`-3^2 = -9`、`(-3)^2 = 9`、`(-2)^-3 = -0.125`、`-2*-3 = 6`、`sin(-x)` 在 `x=0.4` 与 `-sin(0.4)` 一致、`d/dx(-x^2) = -2x`、`(-x)^2` 化简为 `x^2`。
- **嵌套函数 5/5**：`sin(cos(tan(x)))`、`exp(ln(x^2+1))`、`ln(exp(x))`、`sqrt(abs(x^2-1))`、`sin(cos(exp(atan(x^2+1))))` 的求值或化简结果与预期一致。
- **异常输入 14/14**：空输入、未匹配括号、未知函数、缺少括号的函数调用、非法字符、未绑定变量、除零、`sqrt(-1)`、溢出 `exp(1000)`、`(-2)^x` 求导、无法符号积分 `exp(x^2)`/`sin(x)/x`/`abs(x)`、自适应 Simpson 不收敛，均抛出预期异常类型。

## 自动化测试

最终运行：

```bash
python -m unittest discover -s tests -t . -v
```

实际结果：

```text
Ran 95 tests in 2.722s
OK
```

完整逐项输出保存在 `reports/test_results.txt`。测试分布：

| 测试文件 | 测试数 | 覆盖内容 |
|---|---:|---|
| `tests/test_ast.py` | 7 | 节点校验、不可变性、哈希、遍历、自由变量、打印基础 |
| `tests/test_parser.py` | 11 | 字面量、优先级、结合性、原始 AST 形状、隐式乘法、嵌套函数、打印往返、词法/语法错误、资源限制、恶意输入 |
| `tests/test_eval.py` | 9 | 算术/变量/函数、嵌套求值、`0^0`、绑定错误、定义域错误、溢出、`bind` |
| `tests/test_simplify.py` | 9 | 精确折叠、恒等式、特殊值、零除保护、`expand`、规范打印 |
| `tests/test_diff.py` | 9 | 基本法则、乘积/商、链式、幂函数、高阶、错误、数值求导验证 |
| `tests/test_integrate.py` | 15 | 多项式/幂/三角/双曲/指数/对数/反三角、换元、有理函数部分分式、分部积分、指数×三角、三角幂、二次根式、倒数三角、B、多变量、不支持情形显式报错 |
| `tests/test_numeric.py` | 9 | 已知积分、B、AST 定积分、反向/相等上下限、常函数、容差细化、不收敛、异常被积函数、参数校验 |
| `tests/test_random.py` | 4 | 特别测试 C 的 100 个随机表达式求导数值验证、生成器确定性、不同种子、随机积分成功结果求导回验 |
| `tests/test_special.py` | 13 | 特别测试 A、B、D 的专项断言与数值验证 |
| `tests/test_safety.py` | 3 | 核心源码无 `eval`/`exec`/`__import__`/`sympy`/`numpy`/`scipy` 扫描、mock `builtins.eval/exec` 运行、恶意输入 |
| `tests/test_cli.py` | 6 | CLI 子进程：`parse`/`simplify`/`eval`/`diff`/`integrate`/`definite` 及错误退出码 |

测试过程中实际定位并修复的问题包括：`Add` 化简未展平嵌套和式导致二阶导数未合并同类项、项排序指数方向导致多项式次序不稳定、`0/0` 被系数零规则误化简为 `0`、积分表中 `sqrt(1-x^2)` 等二次根式缺失、以及若干测试期望值与真实数学值不一致（均按实际计算结果核对后修正测试，而非放宽引擎行为）。

`reports/` 中的文件均由实际命令生成：

- `reports/test_results.txt`：`unittest -v` 的原始输出；
- `reports/special_checks.json`：A-D 专项检查汇总与环境信息；
- `reports/random_derivative_report.json`：100 个随机表达式逐条验证明细。

## 功能限制与明确不支持的情况

以下限制是项目边界的一部分；遇到无法符号积分的情形会抛 `IntegrationError`，不会返回占位或猜测结果。

### 语法与表达式

- 仅支持 ASCII 语法；不支持 `π`、`√`、上标、LaTeX、隐式函数复合等写法。
- 仅支持一元函数：`sin cos tan asin acos atan sinh cosh tanh exp ln log sqrt abs`；不支持 `sec csc cot`、`sign`、`floor`、`erf`、多参数函数或用户自定义函数。
- 不支持方程、方程组、赋值、列表、矩阵、复数、向量、极限、级数、求和/求积符号、微分方程、数值求解。
- 不支持 `x(x+1)` 作为隐式乘法（会被判为未知函数）；隐式乘法右侧只接受标识符或 `(`；`(x+1)2`、`2 3` 报错。
- 数值字面量指数绝对值上限 10,000；表达式长度/token 数/嵌套深度有上限（见上）。

### 化简与求值

- 化简器不会自动通分有理式，也不会做三角恒等变换、因式分解、根式有理化或部分分式分解。例如：
  - `d/dx (x/(x+1))` 输出 `-x/(x + 1)^2 + 1/(x + 1)`，而不是合并后的 `1/(x + 1)^2`（两者数值等价）；
  - `sin(x)^2 + cos(x)^2` 不会化简为 `1`；
  - `sqrt(x^2)` 不会化简为 `abs(x)`。
- 化简使用形式代数恒等式，默认原表达式在相关区间有定义：例如 `x/x -> 1`、`x^2/x -> x`、`sqrt(x)^2 -> x`；在 `x=0` 等原式无定义处，这些化简结果不能替代原表达式。`exp(ln(x)) -> x` 也隐含 `x>0` 的定义域假设。
- 数值求值使用双精度 `math` 函数，不是任意精度；`tan` 在极点附近遵循底层 `libm` 的浮点行为（例如直接求值 `tan(pi/2)` 可能得到很大的有限浮点数，而不是精确的“无定义”异常）。
- 负底数非整数次幂按实数主值约定抛 `DomainError`（如 `(-8)^(1/3)` 不返回 `-2`）。
- `abs(u)` 的导数公式 `abs(u)/u * u'` 在 `u=0` 处无定义；`abs(x^2)` 因先化简为 `x^2` 而得到 `2*x`，在 0 处也成立。

### 符号不定积分

已支持的范围见“策略调度顺序”，但**不是完整初等积分器**。以下常见或经典情形目前会显式抛 `IntegrationError`：

- 非初等积分：`exp(x^2)`、`sin(x)/x`、`x^x`、`1/ln(x)`、`exp(x)/x`、`sin(x^2)`、`ln(x)*sin(x)` 等；
- 规则未覆盖的初等积分：`abs(x)`、`sqrt(x^2)`（分段 `|x|`）、`1/(1+cos^2(x))`、`1/(x^4+1)`、`1/(x^5+x+1)`、`x*asin(x)`、`sqrt(x^3+1)`、`sin(x)^2*cos(x)^2`、一般三角/双曲代换类积分等；
- 有理函数积分要求系数为有理数；分母含 `pi`、`e`、符号参数（如 `1/(x^2+a^2)` 对 `a` 符号）时，有理函数算法不适用；`as_rational` 对幂次绝对值超过 32 的情形直接放弃；
- 有理函数分母在提取有理根和四次多项式分解后，若仍有有理数域上不可约的三次及以上因子，则不支持；四次分解只覆盖能分解为两个有理系数二次因子的情形；
- 高次有理函数部分分式可能产生较大的精确线性方程组，性能随次数增长；
- 积分策略有递归深度（20）、换元候选数（60）和展开指数（64）限制；复杂表达式可能因此无法积分；
- 原函数不含积分常数（CLI 会显示 `+ C`）；
- 对数型原函数在可用处使用 `ln(abs(...))`（线性因子、二次根式等）或 `ln(正定二次式)`；使用 `ln(u)` 的基本表公式要求原积分区间满足 `u>0`。某些公式（如 `sqrt(1-x^2)`、`asin(x)`）只在相应实数定义域内有意义，超出定义域求值会抛 `DomainError`；
- 运行时不做形式化证明或自动回代验证；正确性来自明确规则与测试中的求导/数值验证。未覆盖时显式报错，而不是返回“看似正确”的结果。

### 数值定积分（自适应 Simpson）

- 要求积分区间有限，且被积函数在所有采样点（包括端点）可求值并返回有限实数；不处理无穷区间、端点奇点或区间内部奇点的广义积分；`∫₀¹ 1/√x dx` 这类积分会显式报 `NumericalIntegrationError`。
- 对高度振荡或尖锐峰值函数，可能在 `max_depth=20` 或 `max_evaluations=200_000` 内达不到容差并抛错；`tol` 是绝对容差，不是相对容差。
- 误差估计基于 Simpson 的 `|delta|/15` 启发式，不是严格误差上界证明；高精度需求可减小 `tol` 并提高 `max_depth`（上限 60）。
- 只实现自适应 Simpson；没有 Gauss-Kronrod、Romberg、tanh-sinh 或符号定积分求值器。对于 B 这类问题，符号原函数可通过 `F(b)-F(a)` 手动求值，但 API 没有自动处理间断点/奇异性的“符号定积分”功能。

### 随机测试

- 特别测试 C 是数值验证（Richardson 外推五点中心差分，每个表达式 3 个采样点），不是形式化证明；它只说明这些随机表达式在所选取的合法点上符号导数与数值导数一致。
- 随机生成器只生成支持语法内的表达式，并过滤掉在候选采样点不可求值/非有限/数值过大的表达式；生成表达式范围不等同于所有合法数学表达式。完整表达式列表与逐点误差已保存在报告中，可复现、可审计。

## 复现与审计

```bash
cd symbolic-math-engine

# 完整测试（输出重定向到报告文件）
python -m unittest discover -s tests -t . -v > reports/test_results.txt 2>&1
tail -n 5 reports/test_results.txt

# 重新生成 A-D 特别检查与随机验证报告
python scripts/run_validation.py

# 单独查看 CLI 输出
python -m symcalc diff "x^3*sin(x)" --order 2
python -m symcalc integrate "sin(x)/(1+cos(x)^2)"
python -m symcalc definite "sin(x)/(1+cos(x)^2)" --a 0 --b "pi/2" --tol 1e-12 --info
```

本项目没有把任何未实际运行的检查写成“通过”；上述测试计数、误差数值和报告文件均来自本机实际运行结果。
